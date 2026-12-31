// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional decision logs for the sim scorer, off unless `DYN_SESSION_SCHEDULER_LOG_DIR` names
//! a directory. JSON lines, written with `serde_json` (any id is escaped as JSON). The files:
//!
//! - `scheduler.hold.jsonl`: one line per change of a waiting session's gate verdict (a new
//!   hold, a hold whose reason changed, the admit that ends a hold, a refusal at the wait limit
//!   as `expire`): `t`, `session`, `tenant`, `tier`, `class`, `verdict`, `prev`, `step`,
//!   `detail`, `family` (its family's root id; its own id when it is a root or has no
//!   family), and the KV picture `kv {hbm, dram, hot, total}`; a subagent's line adds
//!   `parent` (the parent its requests name). A `behind_earlier` line adds
//!   `ahead`: the session it waits behind, its seat state, whether it is away or KV-blocked,
//!   how long it has waited, and its own last logged verdict and detail (`not held` when it has
//!   no hold on record).
//! - `scheduler.seats.jsonl`: one line per sweep (at most one a second): `t`,
//!   `prefill_rho` (priced prefill seconds let go in the rate rule's window over the prefill
//!   pool's seconds), `prefill_backlog_tokens`, `prefill_workers`, `lobby`, `total_cap`
//!   (the TOTAL budget, tokens: what every seat cap sized from KV reads), and per tier
//!   `seated` (family seats), `riders` (members seated on a family seat), `waiting`,
//!   `waiting_top`, `in_flight` (turns, every member's), `floor`, `hot`, `total`,
//!   and for a `protect` tier `protect {cap, scale, kv_seats, compute_seats, typical_ctx, busy,
//!   judged, missed, step}` (its own seat cap at its last step; `step` is `cut`, `rise`, `none`).
//! - `scheduler.seat.jsonl`: one line per seat event: `t`, `session`, `tenant`, `tier`,
//!   `class`, `family` (the root id after the event), `event` (`seat`, `unseat`, `leave`,
//!   `family`) and `why`, with `waited_s` (seat), `seated_s` and `turns` (unseat), `from`
//!   (family events), and the tier's `seats` after it. Family events: `orphan` (the session
//!   heads a family keyed by its absent parent `from`), `adopt` (the head joined its parent
//!   `from`, which arrived), `promote` (the member became root when root `from` left play).
//! - `scheduler.stats.jsonl`: the fire counters ([`crate::stats`]) with each report and
//!   once at the end (`final: true`).
//! - `scheduler.refuse.jsonl`: one line per family refused by rotation admission: `t`,
//!   `session`, `parent`, `reason` (`no_capacity`), `gate: rotation`, `kind` (`new`,
//!   `lapsed`), `tier`, `seats`, `n`, `rate_per_s` (seatings per second while backlogged),
//!   `projected_wait_s` (null: unbounded), `limit_s`, `admit_share`, `returning_waited_s` (the
//!   longest wait of a returning family) and `rules`, what refused it: `forecast` (the projected
//!   wait), `returning_wait` (a returning family waited half the limit) or both. Seats lines then carry
//!   `rotation` per gated tier ([`crate::rotation::TierRotation`]) and the seat log `lease`
//!   events.
//! - `scheduler.decode.jsonl`: the decode ranks' running-request limit
//!   (`max_num_seqs`) and the times the plugin's count went over it, one line per event:
//!   `t`, `event` (`limit`: a rank's limit became known or changed; `over`: its turns in flight
//!   went past the limit; `under`: back within it), `worker`, `dp_rank`, `limit` (the
//!   engine's), `in_flight` (the larger of `placed` and
//!   `engine_active`), `placed` (turns the router placed on the rank and has not seen end),
//!   `engine_active` (scheduled plus queued at the rank's latest pass, null before one), and on
//!   `under` `over_s` (how long it was over).
//!
//! The writers belong to one scheduler instance; nothing is process-wide. Writes are buffered
//! and flushed every 16 lines, at every sweep ([`DecisionLog::flush_all`], at most once a
//! second live) and on drop. Live, a frontend stopped by a signal may never drop the
//! scheduler, and a quiet log (seat, hold) can take minutes to fill 16 lines, so without the
//! sweep's flush a live reader saw nothing and a stopped run lost its tail.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use parking_lot::Mutex;
use serde::{Serialize, Serializer};

use crate::classify;

pub const LOG_DIR_ENV: &str = "DYN_SESSION_SCHEDULER_LOG_DIR";
/// With the log directory set, `1` also writes `scheduler.forecast.jsonl`, the forecast
/// audit (each forward pass and each finished turn against what the forecast said). A
/// diagnostic: it reads the forecast and never changes a decision.
pub const FORECAST_LOG_ENV: &str = "DYN_SESSION_SCHEDULER_FORECAST_LOG";

/// Seconds rounded to the millisecond.
fn ms(t: f64) -> f64 {
    (t * 1000.0).round() / 1000.0
}

/// The KV picture a verdict was made on, tokens: `hbm` and `dram` are the TOTAL pool's (the
/// prefill pool in disagg), `hot_hbm` the HOT pool's (decode in disagg); `hot` and `total` are
/// the plugin's bookings against them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct KvPicture {
    pub hbm: u64,
    pub dram: u64,
    pub hot_hbm: u64,
    pub hot: u64,
    pub total: u64,
}

/// The records hold session keys; a line has the id the client sent.
fn session_id<S: Serializer>(key: &str, to: S) -> Result<S::Ok, S::Error> {
    to.serialize_str(classify::session_id(key))
}

fn session_id_if_any<S: Serializer>(key: &Option<&str>, to: S) -> Result<S::Ok, S::Error> {
    key.map(classify::session_id).serialize(to)
}

/// The session a `behind_earlier` hold waits behind, as the table sees it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ahead {
    #[serde(serialize_with = "session_id")]
    pub session: String,
    /// `lobby`, `paused`, `seated` or `ended`; `gone` when the table no longer has it.
    pub state: &'static str,
    pub away: bool,
    pub kv_blocked: bool,
    pub waited_s: f64,
}

/// One verdict on a waiting session.
pub struct Verdict<'a> {
    pub t: f64,
    pub session: &'a str,
    pub tenant: &'a str,
    pub tier: &'a str,
    pub class: &'a str,
    /// The parent its requests name (a subagent), on it or not.
    pub parent: Option<&'a str>,
    /// Its family's root id (its own when it rides no seat).
    pub family: &'a str,
    /// `admit`, `expire`, or a hold reason's name.
    pub verdict: &'static str,
    pub detail: String,
    pub kv: KvPicture,
    /// For `behind_earlier`: the session ahead.
    pub ahead: Option<Ahead>,
    /// For `kv_budget` with `fairness.batch_yield` configured: the yield level `y` at the
    /// verdict. Logged only; read by no decision.
    pub yield_scale: Option<f64>,
    /// For a new seat's `kv_budget`: the terms of its `hot_room`. Logged only.
    pub hot_terms: Option<crate::admission::HotTerms>,
}

#[derive(Serialize)]
struct AheadLine<'a> {
    #[serde(flatten)]
    table: &'a Ahead,
    verdict: &'static str,
    detail: Option<&'a str>,
}

#[derive(Serialize)]
struct HoldLine<'a> {
    t: f64,
    #[serde(serialize_with = "session_id")]
    session: &'a str,
    tenant: &'a str,
    tier: &'a str,
    class: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "session_id_if_any")]
    parent: Option<&'a str>,
    #[serde(serialize_with = "session_id")]
    family: &'a str,
    verdict: &'static str,
    prev: &'static str,
    step: Option<()>,
    detail: &'a str,
    kv: KvPicture,
    #[serde(skip_serializing_if = "Option::is_none")]
    ahead: Option<AheadLine<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    yield_scale: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hot_terms: Option<crate::admission::HotTerms>,
}

/// One tier in a seats line.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct TierSeats {
    /// Family seats (top-level sessions seated).
    pub seated: u64,
    /// Members seated on a family seat (not in `seated`).
    pub riders: u64,
    pub waiting: u64,
    pub waiting_top: u64,
    pub in_flight: u64,
    pub floor: u64,
    pub hot: u64,
    pub total: u64,
    /// A `protect` tier's own seat cap at its last step; absent for other tiers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protect: Option<ProtectLine>,
}

/// A `protect` tier's cap and what sized and steered it at its last step
/// ([`crate::fairness::ProtectCap`]).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProtectLine {
    pub cap: Option<f64>,
    pub scale: f64,
    pub kv_seats: Option<f64>,
    pub compute_seats: Option<f64>,
    pub typical_ctx: Option<f64>,
    /// The pool read as busy (a cut needs it).
    pub busy: bool,
    /// Seated turns judged and missed in the steering window, when the tier has a pair.
    pub judged: Option<usize>,
    pub missed: Option<usize>,
    /// The last step's move on the scale: `cut`, `rise` or `none`.
    pub step: &'static str,
}

impl ProtectLine {
    /// A cap's last step, rounded for the log.
    pub fn of(p: &crate::fairness::ProtectCap) -> Self {
        let r2 = |x: f64| (x * 100.0).round() / 100.0;
        Self {
            cap: p.cap.map(r2),
            scale: (p.scale * 10_000.0).round() / 10_000.0,
            kv_seats: p.kv_seats.map(r2),
            compute_seats: p.compute_seats.map(r2),
            typical_ctx: p.typical_ctx.map(f64::round),
            busy: p.busy,
            judged: p.seated.map(|(n, _, _)| n),
            missed: p.seated.map(|(_, m, _)| m),
            step: p.step,
        }
    }
}

/// One seats line.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SeatsLine {
    pub t: f64,
    pub prefill_rho: f64,
    pub prefill_backlog_tokens: u64,
    pub prefill_workers: usize,
    pub lobby: usize,
    /// The TOTAL budget now, tokens ([`crate::inputs::PoolSnapshot::total_budget`]): what the
    /// KV check, the protect cap and the idle-seat headroom size from.
    pub total_cap: u64,
    pub tiers: BTreeMap<String, TierSeats>,
    /// The parked sessions.
    pub parked: ParkedLine,
    /// Per tier, the families refused at the door whose clients still retry: neither parked nor
    /// in line. Left out while there are none.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub refused: BTreeMap<String, crate::telemetry::Refused>,
    /// `admission.rotation_admission`: each gated tier's rotation as this sweep
    /// measured it. Left out while the gate is off.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub rotation: BTreeMap<String, crate::rotation::TierRotation>,
    /// `fairness.batch_yield`: the level after this sweep and the parts it was set from
    /// at the last yield step (`kv`, `guard`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_yield: Option<YieldLine>,
}

/// The batch-yield level on a seats line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct YieldLine {
    pub level: f64,
    pub kv: f64,
    pub guard: f64,
}

/// One rotation-admission refusal, `scheduler.refuse.jsonl` (`gate: rotation`).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RotationRefuseLine<'a> {
    pub t: f64,
    #[serde(serialize_with = "session_id")]
    pub session: &'a str,
    #[serde(serialize_with = "session_id_if_any")]
    pub parent: Option<&'a str>,
    pub reason: &'static str,
    #[serde(flatten)]
    pub refusal: &'a crate::rotation::RotationRefusal,
}

/// The parked sessions on a seats line: every session paused by a rotation or back in
/// the lobby to resume.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ParkedLine {
    /// How many.
    pub n: u64,
    /// Their full contexts, tokens: what could come back.
    pub potential: u64,
    /// What the seated sessions book in TOTAL, tokens.
    pub seated_total: u64,
    /// (seated_total + potential) / the TOTAL budget.
    pub oversub: f64,
}

/// One priced dispatch (`scheduler.price.jsonl`): what the rate rule's meter added for a
/// turn the gate let go, and the cached prefix it was priced at, so the meter can be checked
/// against the engine's own reuse.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PriceLine<'a> {
    pub t: f64,
    pub request: &'a str,
    #[serde(serialize_with = "session_id")]
    pub session: &'a str,
    pub tier: &'a str,
    pub class: &'a str,
    pub isl: u64,
    /// The placed worker's cached prefix over all tiers, tokens (what it was priced at).
    pub cached: u64,
    /// Of `cached`, the part on the host and disk tiers.
    pub cached_lower: u64,
    /// The most any candidate worker had cached, all tiers.
    pub best_cached: u64,
    /// Whether the placed worker was among the candidates seen at classify.
    pub placed_seen: bool,
    pub priced_s: f64,
    /// The class's meter (its rank and above) over the pool, after this dispatch.
    pub rho_class: f64,
    /// `shared_pool`: of `cached`, the shared pool's part, and its load time at
    /// `shared_pool.load_tokens_per_s` (in `priced_s`). Absent without a pool part.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pool_s: Option<f64>,
}

/// One seat event.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SeatEvent<'a> {
    pub t: f64,
    #[serde(serialize_with = "session_id")]
    pub session: &'a str,
    /// The session's family root id after the event (its own when it rides no seat).
    #[serde(serialize_with = "session_id")]
    pub family: &'a str,
    /// Family events: the absent parent (`orphan`), the arrived parent (`adopt`), or the
    /// root that left play (`promote`).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "session_id_if_any")]
    pub from: Option<&'a str>,
    pub tenant: &'a str,
    pub tier: &'a str,
    pub class: &'a str,
    /// `seat`, `unseat` (a seated session gave up its seat), `leave` (a waiting one left
    /// the lobby without a seat), `family` (`why`: `orphan`, `adopt`, `promote`) or `lease`
    /// (an idle member's rotation membership ended; `why`: `expiry`, `prune`).
    pub event: &'static str,
    /// seat: `admit`, `fit_at_limit`, `idle_return` (an idle-ended session came back),
    /// `parent` (a subagent on its parent's seat), `child` (a parent taking over the seat its
    /// subagent, arrived first, held). unseat: `rotate_out` (share preset),
    /// `cycle` (cycle preset), `idle_end`, `session_final`. leave: `expire` (refused at its
    /// wait limit without keeping its place), `cancel`, `overdue` (away past its retry window).
    pub why: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub waited_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seated_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turns: Option<u64>,
    /// The tier's seats after the event.
    pub seats: u64,
    /// A sessionless request's one-request session (`session` is `sessionless:<request id>`):
    /// a scorer leaves these out of session views or counts them. Absent when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sessionless: bool,
    /// A rotation's unseat of the family root: the stopping-point rule it rotated at (`hint`,
    /// `gap`, `max_requests`, `idle`). Absent on every other event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_by: Option<&'static str>,
    /// A seat taken at dispatch: seconds the turn waited in the router queue after the gate
    /// first let it go (prefill capacity, or earlier heads of its class), part of `waited_s`.
    /// Absent when it went at the gate's first go, and on every other event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub router_s: Option<f64>,
    /// A seat: when the gate let the family in, on the clock of `t`. The admitted views time a
    /// turn from here when it was sent before. Absent on every other event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub let_in_t: Option<f64>,
    /// A rotation's unseat (the root and the members parked with it): the rotation's reason,
    /// `fairness::RotateWhy::name` (`slice`, `slice_floor`, `gone`, `share`, `yield`). `why` (`cycle`,
    /// `rotate_out`) cannot tell `share` from `yield`. Absent on every other event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rotate: Option<&'static str>,
}

#[derive(Serialize)]
struct StatsLine<'a> {
    t: f64,
    #[serde(rename = "final")]
    last: bool,
    knobs: &'a [crate::stats::Knob],
    counters: &'a crate::stats::Counters,
}

struct Writer {
    out: BufWriter<File>,
    lines: u64,
}

impl Writer {
    fn open(path: &Path) -> Option<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| tracing::warn!(target: "session_scheduler", path = %path.display(), %e, "decision log not opened"))
            .ok()?;
        Some(Self {
            out: BufWriter::new(file),
            lines: 0,
        })
    }

    fn json<T: Serialize>(&mut self, line: &T) {
        let Ok(text) = serde_json::to_string(line) else {
            return;
        };
        let _ = writeln!(self.out, "{text}");
        self.lines += 1;
        if self.lines.is_multiple_of(16) {
            let _ = self.out.flush();
        }
    }

    fn flush(&mut self) {
        let _ = self.out.flush();
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.out.flush();
    }
}

/// The hold log's name for an order hold (as [`crate::admission::HoldReason::name`]).
const BEHIND_EARLIER: &str = "behind_earlier";

/// Each session's last logged verdict, its detail, and for `behind_earlier` the session it
/// named ahead.
type Last = crate::IdMap<String, (&'static str, String, Option<String>)>;

/// The decision logs of one scheduler.
#[derive(Default)]
pub struct DecisionLog {
    hold: Option<Mutex<(Writer, Last)>>,
    seats: Option<Mutex<Writer>>,
    seat: Option<Mutex<Writer>>,
    stats: Option<Mutex<Writer>>,
    price: Option<Mutex<Writer>>,
    forecast: Option<Mutex<Writer>>,
    /// `DYN_SESSION_SCHEDULER_FORECAST_LOG=turns`: the audit's turn lines only.
    forecast_turns_only: bool,
    refuse: Option<Mutex<Writer>>,
    decode: Option<Mutex<Writer>>,
}

/// One decode-limit event, `scheduler.decode.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DecodeLimitLine {
    pub t: f64,
    pub event: &'static str,
    pub worker: u64,
    pub dp_rank: u32,
    pub limit: Option<u64>,
    pub in_flight: u64,
    pub placed: u64,
    pub engine_active: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub over_s: Option<f64>,
}

impl DecisionLog {
    /// Open the logs under `DYN_SESSION_SCHEDULER_LOG_DIR`, or none when it is unset.
    pub fn from_env() -> Self {
        match std::env::var_os(LOG_DIR_ENV).filter(|d| !d.is_empty()) {
            Some(dir) => Self::in_dir(&PathBuf::from(dir)),
            None => Self::default(),
        }
    }

    pub fn in_dir(dir: &Path) -> Self {
        let _ = std::fs::create_dir_all(dir);
        let open = |name: &str| Writer::open(&dir.join(name)).map(Mutex::new);
        Self {
            hold: Writer::open(&dir.join("scheduler.hold.jsonl"))
                .map(|w| Mutex::new((w, Last::default()))),
            seats: open("scheduler.seats.jsonl"),
            seat: open("scheduler.seat.jsonl"),
            stats: open("scheduler.stats.jsonl"),
            price: open("scheduler.price.jsonl"),
            forecast: std::env::var(FORECAST_LOG_ENV)
                .is_ok_and(|v| v == "1" || v == "turns")
                .then(|| open("scheduler.forecast.jsonl"))
                .flatten(),
            forecast_turns_only: std::env::var(FORECAST_LOG_ENV).is_ok_and(|v| v == "turns"),
            refuse: open("scheduler.refuse.jsonl"),
            decode: open("scheduler.decode.jsonl"),
        }
    }

    /// Test only: the logs of [`Self::in_dir`] with the forecast audit log on whatever the
    /// environment says.
    #[cfg(test)]
    pub(crate) fn in_dir_with_forecast(dir: &Path) -> Self {
        let mut log = Self::in_dir(dir);
        log.forecast = Writer::open(&dir.join("scheduler.forecast.jsonl")).map(Mutex::new);
        log
    }

    pub fn is_on(&self) -> bool {
        self.hold.is_some()
            || self.seats.is_some()
            || self.seat.is_some()
            || self.stats.is_some()
            || self.price.is_some()
            || self.forecast.is_some()
            || self.refuse.is_some()
            || self.decode.is_some()
    }

    /// Whether `verdict` on `session` would be written (a change of verdict), so a caller
    /// computes the line's extras only then.
    pub fn verdict_changes(&self, session: &str, verdict: &'static str) -> bool {
        let Some(hold) = &self.hold else {
            return false;
        };
        let guard = hold.lock();
        let prev = guard.1.get(session).map_or("admit", |(v, _, _)| *v);
        verdict == "expire" || prev != verdict
    }

    /// Whether a `behind_earlier` hold of `session` behind `ahead` names a different
    /// session than its last logged line (written then, though the verdict is unchanged).
    /// False with the hold log off.
    pub fn ahead_changes(&self, session: &str, ahead: &str) -> bool {
        let Some(hold) = &self.hold else {
            return false;
        };
        let guard = hold.lock();
        guard
            .1
            .get(session)
            .is_some_and(|(v, _, a)| *v == BEHIND_EARLIER && a.as_deref() != Some(ahead))
    }

    /// The session `session`'s last logged `behind_earlier` line named ahead; `None`
    /// when its last line is another verdict, or with the hold log off.
    pub fn logged_ahead(&self, session: &str) -> Option<String> {
        let hold = self.hold.as_ref()?;
        let guard = hold.lock();
        guard
            .1
            .get(session)
            .filter(|(v, _, _)| *v == BEHIND_EARLIER)
            .and_then(|(_, _, a)| a.clone())
    }

    /// Note a verdict; written only when it differs from the session's last one, or when
    /// a `behind_earlier` hold names a different session ahead.
    pub fn verdict(&self, v: Verdict<'_>) {
        let Some(hold) = &self.hold else {
            return;
        };
        let mut guard = hold.lock();
        let (writer, last) = &mut *guard;
        let prev = last.get(v.session).map_or("admit", |(p, _, _)| *p);
        let ahead_id = v.ahead.as_ref().map(|a| a.session.clone());
        let ahead_moved = v.verdict == BEHIND_EARLIER
            && last.get(v.session).is_some_and(|(_, _, a)| *a != ahead_id);
        if prev == v.verdict && v.verdict != "expire" && !ahead_moved {
            return;
        }
        if v.verdict == "admit" || v.verdict == "expire" {
            last.remove(v.session);
            if prev == "admit" && v.verdict == "admit" {
                return;
            }
        } else {
            last.insert(
                v.session.to_owned(),
                (v.verdict, v.detail.clone(), ahead_id),
            );
        }
        let ahead = v.ahead.as_ref().map(|a| {
            let (verdict, detail) = last
                .get(&a.session)
                .map_or(("not held", None), |(p, d, _)| (*p, Some(d.as_str())));
            AheadLine {
                table: a,
                verdict,
                detail,
            }
        });
        writer.json(&HoldLine {
            t: ms(v.t),
            session: v.session,
            tenant: v.tenant,
            tier: v.tier,
            class: v.class,
            parent: v.parent,
            family: v.family,
            verdict: v.verdict,
            prev,
            step: None,
            detail: &v.detail,
            kv: v.kv,
            ahead,
            yield_scale: v.yield_scale,
            hot_terms: v.hot_terms,
        });
    }

    /// Flush every log. The sweep calls it after its seats line, so a line is on disk within
    /// one sweep of being written.
    pub fn flush_all(&self) {
        if let Some(w) = &self.hold {
            w.lock().0.flush();
        }
        for w in [
            &self.seats,
            &self.seat,
            &self.stats,
            &self.price,
            &self.forecast,
            &self.refuse,
            &self.decode,
        ]
        .into_iter()
        .flatten()
        {
            w.lock().flush();
        }
    }

    pub fn wants_seats(&self) -> bool {
        self.seats.is_some()
    }

    /// One seats line.
    pub fn seats(&self, line: &SeatsLine) {
        if let Some(w) = &self.seats {
            w.lock().json(line);
        }
    }

    pub fn wants_seat(&self) -> bool {
        self.seat.is_some()
    }

    /// One seat event.
    pub fn seat(&self, mut event: SeatEvent<'_>) {
        if let Some(w) = &self.seat {
            event.t = ms(event.t);
            event.let_in_t = event.let_in_t.map(ms);
            w.lock().json(&event);
        }
    }

    pub fn wants_price(&self) -> bool {
        self.price.is_some()
    }

    /// One priced dispatch.
    pub fn price(&self, mut line: PriceLine<'_>) {
        if let Some(w) = &self.price {
            line.t = ms(line.t);
            line.priced_s = (line.priced_s * 1e6).round() / 1e6;
            line.rho_class = (line.rho_class * 1e4).round() / 1e4;
            w.lock().json(&line);
        }
    }

    pub fn wants_forecast(&self) -> bool {
        self.forecast.is_some()
    }

    /// The audit's per-pass lines (`kind: pass`, `kind: fpm`): off with
    /// `DYN_SESSION_SCHEDULER_FORECAST_LOG=turns` (turn lines only, for long runs).
    pub fn wants_forecast_passes(&self) -> bool {
        self.forecast.is_some() && !self.forecast_turns_only
    }

    /// One forecast audit line.
    pub fn forecast<T: Serialize>(&self, line: &T) {
        if let Some(w) = &self.forecast {
            w.lock().json(line);
        }
    }

    /// One decode-limit event.
    pub fn decode_limit(&self, mut line: DecodeLimitLine) {
        if let Some(w) = &self.decode {
            line.t = ms(line.t);
            line.over_s = line.over_s.map(ms);
            w.lock().json(&line);
        }
    }

    /// One rotation-admission refusal.
    pub fn refuse_rotation(&self, mut line: RotationRefuseLine<'_>) {
        if let Some(w) = &self.refuse {
            line.t = ms(line.t);
            w.lock().json(&line);
        }
    }

    /// The fire counters; `last` for the final line, flushed at once.
    pub fn stats(
        &self,
        t: f64,
        last: bool,
        knobs: &[crate::stats::Knob],
        counters: &crate::stats::Counters,
    ) {
        if let Some(w) = &self.stats {
            let mut w = w.lock();
            w.json(&StatsLine {
                t: ms(t),
                last,
                knobs,
                counters,
            });
            if last {
                w.flush();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict<'a>(t: f64, session: &'a str, v: &'static str) -> Verdict<'a> {
        Verdict {
            t,
            session,
            tenant: "gold",
            tier: "gold",
            class: "standard",
            parent: None,
            family: session,
            verdict: v,
            detail: String::new(),
            kv: KvPicture::default(),
            ahead: None,
            yield_scale: None,
            hot_terms: None,
        }
    }

    /// A rotation's unseat names the stopping-point rule it came at; no other line carries
    /// the field, so older readers see the lines they knew.
    #[test]
    fn only_a_rotation_unseat_carries_its_stopping_point_rule() {
        let mut e = SeatEvent {
            t: 1.0,
            session: "s",
            family: "s",
            from: None,
            tenant: "B",
            tier: "silver",
            class: "standard",
            event: "unseat",
            why: "cycle",
            waited_s: None,
            seated_s: Some(2.0),
            turns: Some(3),
            seats: 4,
            sessionless: false,
            stop_by: Some("hint"),
            router_s: None,
            let_in_t: None,
            rotate: Some("slice"),
        };
        let j = serde_json::to_value(&e).unwrap();
        assert_eq!(j["stop_by"], "hint");
        assert_eq!(j["rotate"], "slice");
        e.stop_by = None;
        e.rotate = None;
        let j = serde_json::to_value(&e).unwrap();
        assert!(j.get("stop_by").is_none());
        assert!(j.get("rotate").is_none());
    }

    #[test]
    fn hold_lines_are_written_on_change_only_and_read_as_json() {
        let dir = std::env::temp_dir().join(format!("ss-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let log = DecisionLog::in_dir(&dir);
            assert!(log.is_on());
            log.verdict(verdict(1.0, "a", "admit"));
            log.verdict(verdict(2.0, "a", "kv_budget"));
            log.verdict(verdict(3.0, "a", "kv_budget"));
            log.verdict(verdict(4.0, "a", "behind_earlier"));
            log.verdict(verdict(5.0, "a", "admit"));
        }
        let holds = std::fs::read_to_string(dir.join("scheduler.hold.jsonl")).unwrap();
        let verdicts: Vec<&str> = holds
            .lines()
            .map(|l| {
                assert!(l.starts_with("{\"t\":"));
                l.split("\"verdict\":\"")
                    .nth(1)
                    .unwrap()
                    .split('"')
                    .next()
                    .unwrap()
            })
            .collect();
        assert_eq!(verdicts, ["kv_budget", "behind_earlier", "admit"]);
        assert!(holds.contains("\"prev\":\"kv_budget\""));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_all_puts_a_quiet_log_on_disk_before_sixteen_lines() {
        let dir = std::env::temp_dir().join(format!("ss-log-flush-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let log = DecisionLog::in_dir(&dir);
        log.verdict(verdict(1.0, "a", "kv_budget"));
        let read = || std::fs::read_to_string(dir.join("scheduler.hold.jsonl")).unwrap();
        assert_eq!(read(), "", "one line stays in the buffer");
        log.flush_all();
        assert_eq!(
            read().lines().count(),
            1,
            "flush_all writes it while the log lives"
        );
        drop(log);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn off_without_a_directory() {
        let log = DecisionLog::default();
        assert!(!log.is_on());
        log.verdict(verdict(1.0, "a", "kv_budget"));
    }
}
