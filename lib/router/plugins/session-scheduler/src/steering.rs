// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-time tracking of the promised (tier, class) pairs, and what other controls read from it.
//!
//! Every turn of a promised pair lands in its pair's outcome window, clocked from the turn's
//! first offer (a retry inherits it). A turn refused at its wait limit counts as missed. A
//! second window per pair holds only turns of seated sessions, clocked from the seat if that
//! came later, so a wait in the lobby is left out.
//!
//! - [`Steering::at_risk`]: the highest-tier pair under its target. Its tier keeps its unused KV
//!   reserve.
//! - [`Steering::seated_at_risk`]: the pairs whose seated turns miss their target. Same use.
//! - [`Steering::seated_lateness`]: what the `protect` tiers' seat caps are steered by.
//! - [`Steering::guard_level`]: how much a class's lateness asks of the batch yield.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::config::SessionSchedulerConfig;

/// The window on-time shares are read over, seconds.
pub const FAST_WINDOW_S: f64 = 300.0;
/// The longest a window that holds too few turns grows to, seconds.
pub const SLOW_WINDOW_S: f64 = 1800.0;
/// How often the `protect` caps are stepped, and how soon a held turn with no due time is
/// asked again.
pub const STEP_S: f64 = 10.0;
/// Judged turns a guard, a `protect` cap or a seated pair needs to be read.
pub const MIN_JUDGED: usize = 30;
/// Judged turns a pair needs to be at risk ([`Steering::at_risk`]).
const AT_RISK_MIN_JUDGED: usize = 20;
/// Added to a class's target by its guard.
const GUARD_MARGIN: f64 = 0.02;
/// The z of the guard's Wilson bound (95 %).
const GUARD_Z: f64 = 1.96;
/// Turns from the first seconds after the start are left out of the seated windows.
const WARMUP_S: f64 = 600.0;

/// Key of one offered turn: its session and its first offer (nanoseconds on the scheduler's
/// clock). A client retry inherits the first offer, so a refused turn and its retry are one turn.
pub type TurnKey = (Arc<str>, u64);

/// A (tier, class) pair.
pub type PairKey = (String, String);

/// One offered turn of a pair, judged as the scorer judges it.
#[derive(Clone, Debug)]
struct Rec {
    session: Arc<str>,
    /// The turn's first offer (its index key), nanoseconds.
    offer_ns: u64,
    /// When its clock starts (its first offer, or for a seated window its seat if later).
    arrived: f64,
    first_token: Option<f64>,
    /// The finished decode's ITL verdict (`None` while it runs or if it never ran).
    itl_ok: Option<bool>,
}

/// The offered turns of one pair, by arrival. A turn is
/// judged once its TTFT deadline has passed: it is a miss when no first token came within the
/// pair's TTFT target of its first offer (a refusal, or a turn still waiting, included), and
/// otherwise judged when its decode finished, on its ITL. A window at `now` over `span_s`
/// covers the turns that arrived in `[now - span_s - ttft, now - ttft]`, so a stuck turn counts
/// as missed as soon as its deadline passes, not when it is finally refused.
#[derive(Clone, Debug, Default)]
pub struct Window {
    ttft_s: f64,
    recs: BTreeMap<(u64, u64), Rec>,
    next_seq: u64,
}

fn nanos(t: f64) -> u64 {
    (t.max(0.0) * 1e9) as u64
}

impl Window {
    pub fn new(ttft_s: f64) -> Self {
        Self {
            ttft_s,
            ..Self::default()
        }
    }

    fn insert(&mut self, arrived: f64, session: Arc<str>, offer_ns: u64) -> (u64, u64) {
        let key = (nanos(arrived), self.next_seq);
        self.next_seq += 1;
        self.recs.insert(
            key,
            Rec {
                session,
                offer_ns,
                arrived,
                first_token: None,
                itl_ok: None,
            },
        );
        key
    }

    /// Forget turns that arrived more than [`SLOW_WINDOW_S`] plus the TTFT target before `now`.
    /// Returns the index keys dropped.
    fn trim(&mut self, now: f64) -> Vec<TurnKey> {
        let mut out = Vec::new();
        while let Some(entry) = self.recs.first_entry() {
            if now - entry.get().arrived <= SLOW_WINDOW_S + self.ttft_s {
                break;
            }
            let r = entry.remove();
            out.push((r.session, r.offer_ns));
        }
        out
    }

    /// (judged, missed) among the turns in `[now - span_s - ttft, now - ttft]`.
    pub fn count(&self, now: f64, span_s: f64) -> (usize, usize) {
        let hi = now - self.ttft_s;
        let lo = hi - span_s;
        let (mut n, mut miss) = (0, 0);
        let span = (nanos(lo), 0)..=(nanos(hi.max(0.0)), u64::MAX);
        for r in self.recs.range(span).map(|(_, r)| r) {
            if r.arrived < lo || r.arrived > hi {
                continue;
            }
            let ttft_ok = r.first_token.is_some_and(|f| f - r.arrived <= self.ttft_s);
            let met = match (ttft_ok, r.itl_ok) {
                (false, _) => false,
                (true, Some(ok)) => ok,
                (true, None) => continue,
            };
            n += 1;
            miss += usize::from(!met);
        }
        (n, miss)
    }
}

/// (judged, missed) over the turns of `windows` pooled, from [`FAST_WINDOW_S`] back, doubling
/// up to `most_s` until it holds [`MIN_JUDGED`]. No turn from before `since_s` counts.
fn grown(windows: &[&Window], now: f64, most_s: f64, since_s: f64) -> (usize, usize) {
    let reach_s = now - since_s;
    let count = |span: f64| {
        let span = span.min(reach_s);
        if span <= 0.0 {
            return (0, 0);
        }
        windows.iter().fold((0, 0), |(n, m), w| {
            let (wn, wm) = w.count(now, span);
            (n + wn, m + wm)
        })
    };
    let mut span = FAST_WINDOW_S;
    let mut read = count(span);
    while read.0 < MIN_JUDGED && span < most_s {
        span = (span * 2.0).min(most_s);
        read = count(span);
    }
    read
}

/// Wilson score interval for `k` of `n`.
pub fn wilson(k: usize, n: usize, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n_f = n as f64;
    let p = k as f64 / n_f;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let centre = (p + z2 / (2.0 * n_f)) / denom;
    let half = z * ((p * (1.0 - p) / n_f + z2 / (4.0 * n_f * n_f)).sqrt()) / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// One promised pair.
#[derive(Clone, Debug, PartialEq)]
struct Pair {
    tier: String,
    class: String,
    target: f64,
}

/// The outcome windows of every promised pair.
#[derive(Debug)]
pub struct Steering {
    pairs: Vec<Pair>,
    windows: BTreeMap<PairKey, Window>,
    /// Where each tracked turn sits: its pair and its window key.
    index: HashMap<TurnKey, (PairKey, (u64, u64))>,
    /// Per class with promised pairs, its guard's `(judged, burn)` at the last step:
    /// on the grown window, and on the fast window alone.
    guard_burn: BTreeMap<String, [(usize, f64); 2]>,
    /// Every promised pair, judged on its seated turns only: a turn enters when its session
    /// holds a seat, clocked from the later of its first offer and the seat, so the wait for a
    /// seat in the lobby is left out.
    seated: BTreeMap<PairKey, Window>,
    seated_index: HashMap<TurnKey, (PairKey, (u64, u64))>,
}

impl Steering {
    pub fn new(config: &SessionSchedulerConfig) -> Self {
        let pairs: Vec<Pair> = config
            .promised_pairs()
            .into_iter()
            .map(|(tier, class, target)| Pair {
                tier,
                class,
                target,
            })
            .collect();
        let windows: BTreeMap<PairKey, Window> = pairs
            .iter()
            .filter_map(|p| {
                let ttft = config.service_level(&p.class)?.ttft()?.as_secs_f64();
                Some(((p.tier.clone(), p.class.clone()), Window::new(ttft)))
            })
            .collect();
        Self {
            pairs,
            seated: windows.clone(),
            windows,
            index: HashMap::new(),
            guard_burn: BTreeMap::new(),
            seated_index: HashMap::new(),
        }
    }

    fn key(session: &str, first_offer_s: f64) -> TurnKey {
        (Arc::from(session), nanos(first_offer_s))
    }

    /// A turn of a promised pair was offered (or retried: a retry keeps its first offer, so it
    /// stays one turn). Other pairs are ignored.
    pub fn offer(&mut self, tier: &str, class: &str, session: &str, first_offer_s: f64) {
        let pair = (tier.to_owned(), class.to_owned());
        let Some(w) = self.windows.get_mut(&pair) else {
            return;
        };
        let key = Self::key(session, first_offer_s);
        if self.index.contains_key(&key) {
            return;
        }
        let at = w.insert(first_offer_s, Arc::clone(&key.0), key.1);
        for k in w.trim(first_offer_s) {
            self.index.remove(&k);
        }
        self.index.insert(key, (pair, at));
    }

    /// A turn of a promised pair whose session holds a seat, clocked from `from_s`: its first
    /// offer when the session was seated already, else the moment it took the seat. Turns of
    /// sessions that never seat (refused at their wait limit) never enter. Other pairs are
    /// ignored.
    pub fn seated_offer(
        &mut self,
        tier: &str,
        class: &str,
        session: &str,
        first_offer_s: f64,
        from_s: f64,
    ) {
        let pair = (tier.to_owned(), class.to_owned());
        let Some(w) = self.seated.get_mut(&pair) else {
            return;
        };
        let key = Self::key(session, first_offer_s);
        if self.seated_index.contains_key(&key) {
            return;
        }
        let start = from_s.max(first_offer_s);
        let at = w.insert(start, Arc::clone(&key.0), key.1);
        for k in w.trim(start) {
            self.seated_index.remove(&k);
        }
        self.seated_index.insert(key, (pair, at));
    }

    fn recs_mut(&mut self, session: &str, first_offer_s: f64) -> impl Iterator<Item = &mut Rec> {
        let key = Self::key(session, first_offer_s);
        let offered = self
            .index
            .get(&key)
            .and_then(|(pair, at)| self.windows.get_mut(pair)?.recs.get_mut(at));
        let seated = self
            .seated_index
            .get(&key)
            .and_then(|(pair, at)| self.seated.get_mut(pair)?.recs.get_mut(at));
        offered.into_iter().chain(seated)
    }

    /// The turn's first token came at `t`.
    pub fn first_token(&mut self, session: &str, first_offer_s: f64, t: f64) {
        for r in self.recs_mut(session, first_offer_s) {
            r.first_token.get_or_insert(t);
        }
    }

    /// The turn's decode finished; `itl_ok` is its ITL verdict.
    pub fn finished(&mut self, session: &str, first_offer_s: f64, itl_ok: bool) {
        for r in self.recs_mut(session, first_offer_s) {
            r.itl_ok = Some(itl_ok);
        }
    }

    /// A `protect` tier's seated turns (pooled over its promised pairs) in the grown window:
    /// (judged, missed), and the tier's lowest target. `None` when the tier has no tracked pair.
    pub fn seated_lateness(&self, tier: &str, now: f64) -> Option<(usize, usize, f64)> {
        let mut windows = Vec::new();
        let mut target = f64::INFINITY;
        for p in self.pairs.iter().filter(|p| p.tier == tier) {
            if let Some(w) = self.seated.get(&(p.tier.clone(), p.class.clone())) {
                windows.push(w);
                target = target.min(p.target);
            }
        }
        if windows.is_empty() {
            return None;
        }
        let (n, missed) = grown(&windows, now, SLOW_WINDOW_S, WARMUP_S);
        Some((n, missed, target))
    }

    /// The promised pairs whose seated turns miss their target now: in the grown window, at
    /// least [`MIN_JUDGED`] judged and the missed share over the pair's miss budget. Seated
    /// turns only, so a wait in the lobby never makes a pair read late.
    pub fn seated_at_risk(&self, now: f64) -> Vec<(String, String)> {
        let late = |p: &&Pair| {
            let w = self.seated.get(&(p.tier.clone(), p.class.clone()));
            w.is_some_and(|w| {
                let (n, missed) = grown(&[w], now, SLOW_WINDOW_S, WARMUP_S);
                n >= MIN_JUDGED && missed as f64 > (1.0 - p.target) * n as f64
            })
        };
        let pairs = self.pairs.iter().filter(late);
        pairs.map(|p| (p.tier.clone(), p.class.clone())).collect()
    }

    /// How much `class`'s guard asks of the yield class, in [0, 1], at the last guard step:
    /// `(burn - 1) / band`, on the grown window ([`Self::step_guards`]). No judged turn is no need.
    /// With `measured`, it reads the fast window alone, and fewer than [`MIN_JUDGED`] turns there
    /// ask nothing. A class with no promised pair asks nothing.
    pub fn guard_level(&self, class: &str, measured: bool, band: f64) -> f64 {
        if !self.pairs.iter().any(|p| p.class == class) {
            return 0.0;
        }
        match self.guard_burn.get(class).map(|b| b[usize::from(measured)]) {
            Some((n, burn)) if n >= MIN_JUDGED || !measured => {
                ((burn - 1.0) / band).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// Test feed: a turn of (tier, class) that arrived at `t`, on time or missed.
    pub fn record(&mut self, tier: &str, class: &str, session: &str, t: f64, met: bool) {
        self.offer(tier, class, session, t);
        if met {
            self.first_token(session, t, t);
            self.finished(session, t, true);
        }
    }

    pub fn window(&self, tier: &str, class: &str) -> Option<&Window> {
        self.windows.get(&(tier.to_owned(), class.to_owned()))
    }

    /// The highest-tier promised pair under its target in the fast window (at least
    /// [`AT_RISK_MIN_JUDGED`] judged), with its tier's shed rank.
    pub fn at_risk(
        &self,
        config: &SessionSchedulerConfig,
        now: f64,
    ) -> Option<(usize, String, String)> {
        let late = |p: &&Pair| {
            let w = self.window(&p.tier, &p.class);
            w.is_some_and(|w| {
                let (n, missed) = w.count(now, FAST_WINDOW_S);
                n >= AT_RISK_MIN_JUDGED && 1.0 - missed as f64 / (n as f64) < p.target
            })
        };
        let pairs = self.pairs.iter().filter(late);
        pairs
            .map(|p| (config.shed_rank(&p.tier), p.tier.clone(), p.class.clone()))
            .max_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
    }

    /// Read each class's guard: its promised pairs' turns pooled, against the budget of its
    /// lowest target plus [`GUARD_MARGIN`]. The burn is the miss rate over that budget, with the
    /// rate at its Wilson upper bound. Under [`MIN_JUDGED`] turns it is at the lower one: only what these few turns prove,
    /// since the upper bound of a few turns is high however well they did. Turns count from the
    /// start: a late one is as late then as later.
    pub fn step_guards(&mut self, now: f64) {
        let mut classes: BTreeMap<&str, (Vec<&Window>, f64)> = BTreeMap::new();
        for p in &self.pairs {
            let Some(w) = self.windows.get(&(p.tier.clone(), p.class.clone())) else {
                continue;
            };
            let e = classes
                .entry(p.class.as_str())
                .or_insert((Vec::new(), f64::INFINITY));
            e.0.push(w);
            e.1 = e.1.min(p.target);
        }
        let mut burns = BTreeMap::new();
        for (class, (windows, target)) in classes {
            let budget = (1.0 - (target + GUARD_MARGIN).min(0.999)).max(1e-9);
            let burn = |most_s: f64| {
                let (n, missed) = grown(&windows, now, most_s, 0.0);
                let (low, high) = wilson(missed, n, GUARD_Z);
                (n, if n < MIN_JUDGED { low } else { high } / budget)
            };
            burns.insert(class.to_owned(), [burn(SLOW_WINDOW_S), burn(FAST_WINDOW_S)]);
        }
        self.guard_burn = burns;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::m1;

    fn feed(s: &mut Steering, tier: &str, from: f64, to: f64, every: f64, miss_each: usize) {
        let mut t = from;
        let mut i = 0usize;
        while t < to {
            let session = format!("{tier}{}", i % 10);
            s.record(
                tier,
                "standard",
                &session,
                t,
                miss_each == 0 || !i.is_multiple_of(miss_each),
            );
            t += every;
            i += 1;
        }
    }

    #[test]
    fn windows_count_the_span_and_trim() {
        let mut w = Window::default();
        for t in 0..100u32 {
            let t = f64::from(t);
            let key = w.insert(t, Arc::from("s"), nanos(t));
            if t % 4.0 != 0.0 {
                let r = w.recs.get_mut(&key).unwrap();
                (r.first_token, r.itl_ok) = (Some(t), Some(true));
            }
        }
        assert_eq!(w.count(99.0, 9.5), (10, 2));
        assert_eq!(w.count(99.0, 1000.0), (100, 25));
        w.trim(SLOW_WINDOW_S + 89.0);
        assert_eq!(w.count(99.0, 1000.0).0, 11);
    }

    /// The guard reads a grown window until it holds enough turns, the fast one alone when
    /// asked for measured turns, and turns from the start on.
    #[test]
    fn a_guard_grows_its_window_and_reads_from_the_start() {
        let mut s = Steering::new(&m1());
        let level = |s: &mut Steering, now: f64, measured| {
            s.step_guards(now);
            s.guard_level("standard", measured, 0.5)
        };
        assert_eq!(level(&mut s, 5.0, false), 0.0, "nothing judged");
        feed(&mut s, "silver", 100.0, 140.0, 1.0, 1);
        assert_eq!(level(&mut s, 200.0, true), 1.0, "forty late turns");
        // Older than the fast window: the grown one still holds them.
        assert_eq!(level(&mut s, 800.0, true), 0.0);
        assert_eq!(level(&mut s, 800.0, false), 1.0);
        // On time: no need.
        feed(&mut s, "silver", 3000.0, 3600.0, 1.0, 0);
        assert_eq!(level(&mut s, 3700.0, false), 0.0);
    }

    /// Under [`MIN_JUDGED`] turns the guard asks only what they prove, and reads no measured need.
    #[test]
    fn a_few_turns_ask_only_what_they_prove() {
        for (late, of, asks) in [
            (1, 1, 0.0),
            (0, 5, 0.0),
            (5, 10, 0.0),
            (3, 3, 1.0),
            (15, 20, 1.0),
        ] {
            let mut s = Steering::new(&m1());
            for i in 0..of {
                let t = 10.0 + i as f64;
                s.record("silver", "standard", &format!("s{i}"), t, i >= late);
            }
            s.step_guards(60.0);
            let level = |measured| s.guard_level("standard", measured, 0.5);
            assert_eq!(level(false), asks, "{late} of {of}");
            assert_eq!(level(true), 0.0, "{late} of {of}");
        }
    }

    #[test]
    fn wilson_brackets_the_rate() {
        let (lo, hi) = wilson(10, 100, 1.96);
        assert!(lo < 0.1 && hi > 0.1);
        assert_eq!(wilson(0, 0, 1.96), (0.0, 1.0));
    }

    #[test]
    fn at_risk_names_the_highest_tier_pair_under_target() {
        let c = m1();
        let mut s = Steering::new(&c);
        feed(&mut s, "silver", 0.0, 100.0, 1.0, 2);
        assert_eq!(
            s.at_risk(&c, 100.0),
            Some((1, "silver".into(), "standard".into()))
        );
        feed(&mut s, "gold", 0.0, 100.0, 1.0, 5);
        assert_eq!(s.at_risk(&c, 100.0).unwrap().1, "gold");
        assert_eq!(s.at_risk(&c, 1000.0), None, "outside the fast window");
    }

    /// A pair is at risk on its seated turns once enough
    /// are judged and the missed share is over the pair's budget; a late lobby wait
    /// (offered turns) never counts.
    #[test]
    fn seated_at_risk_reads_seated_turns_once_enough_are_judged() {
        let c = m1();
        let seated = |st: &mut Steering, tier: &str, n: usize, late: usize, t0: f64| {
            for i in 0..n {
                let id = format!("{tier}-{t0}-{i}");
                let t = t0 + i as f64;
                st.seated_offer(tier, "standard", &id, t, t);
                st.first_token(&id, t, if i < late { t + 20.0 } else { t + 1.0 });
                st.finished(&id, t, true);
            }
        };
        let mut st = Steering::new(&c);
        // Past the warm-up. 20 of 20 silver turns late: under MIN_JUDGED.
        seated(&mut st, "silver", 20, 20, 1000.0);
        assert!(st.seated_at_risk(1100.0).is_empty(), "thin");
        // 40 judged, 20 missed: .5 over silver's .3 budget.
        seated(&mut st, "silver", 20, 0, 1030.0);
        assert_eq!(
            st.seated_at_risk(1100.0),
            [("silver".to_owned(), "standard".to_owned())]
        );
        // Gold on time: not at risk. 60 silver judged, 20 missed (.33): still over .3.
        seated(&mut st, "gold", 40, 0, 1000.0);
        seated(&mut st, "silver", 20, 0, 1060.0);
        assert_eq!(st.seated_at_risk(1100.0).len(), 1);
        // 80 judged, 20 missed (.25): within budget.
        seated(&mut st, "silver", 20, 0, 1080.0);
        assert!(st.seated_at_risk(1110.0).is_empty());
        // Offered turns that waited in the lobby and missed do not count.
        let mut st = Steering::new(&c);
        for i in 0..40 {
            st.record(
                "silver",
                "standard",
                &format!("w{i}"),
                1000.0 + i as f64,
                false,
            );
        }
        assert!(st.seated_at_risk(1100.0).is_empty());
    }
}
