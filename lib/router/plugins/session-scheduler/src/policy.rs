// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `request_classifier.parameters` of the router policy file, as an operator writes it, and how
//! it becomes the settings the scheduler runs on ([`SessionSchedulerConfig`]).
//!
//! The file has four parts and one optional one:
//! - `tier_order`: the tiers, best first. The only source of who goes before whom.
//! - `tiers`: the promises. A family (a session and its sub-agents) is the unit of every limit.
//! - `engine_and_cache` and `speed_table`: facts about the deployment.
//! - `advanced`: overrides of the tuning defaults below. Leave a setting out to keep its default.
//!
//! The defaults were measured on one model and one GPU type (DeepSeek-V4.1-Flash on GB200). A
//! default that depends on the tier comes from what the operator wrote for it (`when_full`,
//! `on_time`), never from the tier's name.
//!
//! The latency targets are not here: they are `slo_ttft_ms` and `slo_itl_ms` of the file's own
//! `policy_classes`.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;

use dynamo_kv_router::plugins::request_classifier::PolicyClassTargets;
use serde::Deserialize;

use crate::config::{
    Admission, BatchYield, Checks, ComputeBudget, ConfigError, Fairness, Identity, IdleSeats,
    KvAware, Preset, QueueModelConfig, RateRule, RotationAdmission, RotationTier,
    SessionSchedulerConfig, Sessions, SharedPool, StepTable, TierConfig, WithinTier,
    check_tier_order, invalid,
};

/// Share of the decode pool's GPU KV that turns in flight may book.
const HOT_SHARE: f64 = 0.9;
/// Share of the seated-context KV budget that seats may book.
const TOTAL_HEADROOM: f64 = 0.95;
/// A decode step may take this share of the tightest promised ITL.
const DECODE_HEADROOM: f64 = 0.9;
/// A new family joins a gated tier while its projected wait is within this share of `max_wait_s`.
/// The limit is the operator's promise, who may already hold some back, so only a tenth is kept.
const ADMIT_BELOW: f64 = 0.9;
/// The forecast wait of a new family is raised until it covers this share of recent families.
const LET_IN_ON_TIME: f64 = 0.9;
/// Session state is kept this long without a request.
const IDLE_END_S: f64 = 86_400.0;
/// Requests after which a family that never pauses is at a stopping point.
const MAX_REQUESTS: u32 = 64;
/// `cycle`: stopping points, and seat time, before a seat may rotate.
const CYCLE_STOPS: u32 = 8;
const MIN_SEAT_S: f64 = 120.0;
/// Prefill rate threshold of a class with an on-time goal, and of the others.
const RATE_THRESHOLD_PROMISED: f64 = 0.95;
const RATE_THRESHOLD_OTHER: f64 = 0.85;
/// Share of the HOT budget a tier without an on-time goal may book beside a tier with one. In a
/// policy without any goal there is nothing to keep the rest for, and each tier may book it all.
const GATE_SHARE_NO_GOAL: f64 = 0.25;
/// Uncached prompt tokens past which a turn is a long prefill.
const LONG_PROMPT_TOKENS: u64 = 65_536;

/// The KV share and the seats kept for a tier, by what it does when full.
fn kept_for(when_full: Preset) -> (f64, u32) {
    match when_full {
        Preset::Protect => (0.3, 2),
        Preset::Cycle => (0.0, 1),
        Preset::Share => (0.0, 0),
    }
}

/// `request_classifier.parameters`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyParameters {
    /// Every tier once, the best first. A waiting family of an earlier tier is served first, and
    /// when room runs short the last tier gives way first. The order of the keys in `tiers` means
    /// nothing.
    pub tier_order: Vec<String>,
    pub tiers: BTreeMap<String, Tier>,
    pub engine_and_cache: EngineAndCache,
    pub speed_table: SpeedTable,
    #[serde(default)]
    pub advanced: Advanced,
}

/// What a tier is promised. Every limit counts families: a session and its sub-agents.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tier {
    /// No longer a setting: a file that has it is refused with what to write instead.
    #[serde(default, rename = "share")]
    removed_share: Removed<TierShare>,
    /// The share of turns that must meet the class's TTFT and ITL targets. Absent: best effort.
    pub on_time: Option<f64>,
    /// The policy class `on_time` is judged in, or the class a tier without a goal sends.
    /// Default: `advanced.default_class`.
    pub class: Option<String>,
    /// What happens when more families want a seat than fit.
    pub when_full: Preset,
    /// The longest a waiting turn is held before a 429. On a `cycle` tier also the longest wait
    /// between a family's turns that rotation aims for, and the bound new families are admitted
    /// against.
    pub max_wait_s: f64,
    /// `cycle`: the stopping points a family reaches before it gives its seat to a waiting one. Not
    /// a minimum: one is enough once a family has waited half of `max_wait_s`.
    pub cycle_stops: Option<u32>,
    /// `cycle`: the seat time a family has before it gives its seat away. It does not apply once a
    /// family has waited half of `max_wait_s`.
    pub min_seat_s: Option<f64>,
    /// How long a family keeps its place after the scheduler took its seat for a waiting one.
    /// Default: always, so its next turn joins the line however full the tier is. With a number,
    /// a family that comes back later is judged like a new one and may be refused, though it was
    /// let in before.
    pub keep_place_s: Option<f64>,
}

/// Facts about the engines and the shared cache. The scheduler cannot read them yet, so they are
/// written by hand and must match the deployment.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineAndCache {
    /// Usable KV of the pool the prefill workers share, tokens. Absent: no shared pool, and
    /// seats book against the workers' own HBM and host tiers.
    pub capacity_tokens: Option<u64>,
    /// How fast a prefill worker loads KV from the shared pool, tokens per second.
    pub load_tokens_per_s: Option<f64>,
    /// The prefill engine's new tokens per step (vLLM `--max-num-batched-tokens`).
    pub budget_tokens: u64,
    /// The most new tokens one long prompt takes per step (vLLM
    /// `--long-prefill-token-threshold`; 0: off).
    pub long_prefill_tokens: u64,
    /// vLLM `--long-prefill-token-threshold-adaptive`.
    pub adaptive: bool,
}

/// The engine's measured step times: the path of a YAML file with a [`StepTable`], absolute or
/// relative to the router's working directory, or the table itself.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(
    untagged,
    expecting = "speed_table must be the path of a step table file, or a step table"
)]
pub enum SpeedTable {
    File(String),
    Inline(StepTable),
}

/// Overrides of the tuning defaults.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Advanced {
    /// The class of a request that names none. Default `standard`.
    pub default_class: Option<String>,
    /// The tier of a request that names none or an unknown one. Default: the last of `tier_order`.
    pub default_tier: Option<String>,
    pub hot_share: Option<f64>,
    pub total_headroom: Option<f64>,
    pub decode_headroom: Option<f64>,
    pub admit_below: Option<f64>,
    pub let_in_on_time: Option<f64>,
    pub idle_end_s: Option<f64>,
    pub max_requests: Option<u32>,
    /// Prefill rate threshold per policy class.
    pub rate_thresholds: BTreeMap<String, f64>,
    pub tiers: BTreeMap<String, TierTuning>,
    /// No longer a setting: a file that has it is refused with what to write instead.
    #[serde(rename = "shed_order")]
    removed_shed_order: Removed<ShedOrder>,
    /// Which class gives way to which. Default: the class of the tiers without a goal gives way to
    /// the classes with one.
    pub batch_yield: Option<BatchYield>,
    /// The tiers that refuse a new family early when its projected wait is too long. Default: the
    /// `cycle` tiers. A `share` tier may be listed; it uses its own `max_wait_s`.
    pub rotation_admission_tiers: Option<Vec<String>>,
}

/// Overrides for one tier.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TierTuning {
    pub kv_reserve: Option<f64>,
    pub floor_seats: Option<u32>,
    pub gate_share: Option<f64>,
}

/// A setting the file no longer has. Reading one is an error that says what to write instead.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Removed<T>(PhantomData<T>);

impl<T> Default for Removed<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

trait Replaced {
    const WRITE_INSTEAD: &'static str;
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TierShare;

impl Replaced for TierShare {
    const WRITE_INSTEAD: &'static str = "a tier has no `share` any more: remove it from every \
        tier, and list the tiers beside `tiers`, best first, for example \
        `tier_order: [gold, silver, bronze]`";
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ShedOrder;

impl Replaced for ShedOrder {
    const WRITE_INSTEAD: &'static str = "there is no `advanced.shed_order` any more: write the \
        same tiers the other way round, best first, as `tier_order` beside `tiers`, for example \
        `tier_order: [gold, silver, bronze]`";
}

impl<'de, T: Replaced> Deserialize<'de> for Removed<T> {
    fn deserialize<D: serde::Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(serde::de::Error::custom(T::WRITE_INSTEAD))
    }
}

impl SpeedTable {
    fn load(self) -> Result<StepTable, ConfigError> {
        match self {
            Self::Inline(table) => Ok(table),
            Self::File(path) => {
                let text = std::fs::read_to_string(&path)
                    .map_err(|error| invalid(format!("speed_table {path:?}: {error}")))?;
                serde_yaml::from_str(&text)
                    .map_err(|error| invalid(format!("speed_table {path:?}: {error}")))
            }
        }
    }
}

impl EngineAndCache {
    fn shared_pool(&self) -> Result<Option<SharedPool>, ConfigError> {
        match (self.capacity_tokens, self.load_tokens_per_s) {
            (Some(capacity_tokens), Some(load_tokens_per_s)) => Ok(Some(SharedPool {
                capacity_tokens,
                load_tokens_per_s,
            })),
            (None, None) => Ok(None),
            _ => Err(invalid(
                "engine_and_cache needs both capacity_tokens and load_tokens_per_s, or neither",
            )),
        }
    }
}

impl PolicyParameters {
    /// The settings the scheduler runs on: this file, the defaults, and the latency targets of the
    /// file's `policy_classes`. Checked as a whole ([`SessionSchedulerConfig::validate`]).
    pub fn resolve(
        self,
        classes: &[PolicyClassTargets],
    ) -> Result<SessionSchedulerConfig, ConfigError> {
        let Self {
            tier_order,
            tiers,
            engine_and_cache,
            speed_table,
            advanced,
        } = self;
        check_tier_order(&tier_order, tiers.keys())?;
        let default_class = advanced
            .default_class
            .unwrap_or_else(|| "standard".to_owned());
        if let Some(tier) = advanced.tiers.keys().find(|t| !tiers.contains_key(*t)) {
            return Err(invalid(format!(
                "advanced.tiers names unknown tier {tier:?}"
            )));
        }

        let default_tier = advanced
            .default_tier
            .or_else(|| tier_order.last().cloned())
            .unwrap_or_default();
        let class_of = |t: &Tier| t.class.clone().unwrap_or_else(|| default_class.clone());

        let any_goal = tiers.values().any(|t| t.on_time.is_some());
        let mut tenant_tiers = BTreeMap::new();
        let mut within_tier = BTreeMap::new();
        let mut targets: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for (name, t) in &tiers {
            let cycles = t.when_full == Preset::Cycle;
            if !cycles && (t.cycle_stops.is_some() || t.min_seat_s.is_some()) {
                return Err(invalid(format!(
                    "tiers.{name}: cycle_stops and min_seat_s need when_full: cycle"
                )));
            }
            let tuning = advanced.tiers.get(name).cloned().unwrap_or_default();
            let (kv_reserve, floor_seats) = kept_for(t.when_full);
            let gate_share = if t.on_time.is_some() || !any_goal {
                1.0
            } else {
                GATE_SHARE_NO_GOAL
            };
            tenant_tiers.insert(
                name.clone(),
                TierConfig {
                    kv_reserve: tuning.kv_reserve.unwrap_or(kv_reserve),
                    floor_seats: tuning.floor_seats.unwrap_or(floor_seats),
                    gate_share: tuning.gate_share.unwrap_or(gate_share),
                },
            );
            within_tier.insert(
                name.clone(),
                WithinTier {
                    preset: t.when_full,
                    cycle_stops: cycles.then(|| t.cycle_stops.unwrap_or(CYCLE_STOPS)),
                    max_wait_between_turns_s: cycles.then_some(t.max_wait_s),
                    min_seat_s: cycles.then(|| t.min_seat_s.unwrap_or(MIN_SEAT_S)),
                },
            );
            if let Some(goal) = t.on_time {
                targets.insert(name.clone(), BTreeMap::from([(class_of(t), goal)]));
            }
        }

        let promised = |class: &str| targets.values().any(|c| c.contains_key(class));
        let mut thresholds: BTreeMap<String, f64> = classes
            .iter()
            .map(|c| {
                let threshold = if promised(&c.name) {
                    RATE_THRESHOLD_PROMISED
                } else {
                    RATE_THRESHOLD_OTHER
                };
                (c.name.clone(), threshold)
            })
            .collect();
        thresholds.extend(advanced.rate_thresholds);

        let batch_yield = match advanced.batch_yield {
            Some(by) => {
                let others: Vec<String> = classes_without_a_goal(&tiers, class_of, promised)
                    .into_iter()
                    .filter(|class| *class != by.class)
                    .collect();
                if !others.is_empty() {
                    tracing::warn!(
                        target: "session_scheduler",
                        gives_way = %by.class,
                        do_not = %others.join(", "),
                        "only one class gives way to the classes with an on_time goal"
                    );
                }
                Some(by)
            }
            None => yielding(&tiers, class_of, promised)?,
        };

        let gated = advanced.rotation_admission_tiers.unwrap_or_else(|| {
            tiers
                .iter()
                .filter(|(_, t)| t.when_full == Preset::Cycle)
                .map(|(name, _)| name.clone())
                .collect()
        });
        if let Some((name, _)) = tiers
            .iter()
            .find(|(name, t)| t.keep_place_s.is_some() && !gated.contains(name))
        {
            return Err(invalid(format!(
                "tiers.{name}: keep_place_s needs a tier that refuses new families early \
                 (when_full: cycle, or listed in advanced.rotation_admission_tiers)"
            )));
        }
        let mut rotation_tiers = BTreeMap::new();
        for name in gated {
            let Some(t) = tiers.get(&name) else {
                return Err(invalid(format!(
                    "advanced.rotation_admission_tiers names unknown tier {name:?}"
                )));
            };
            let max_cycle_wait_s = t.max_wait_s;
            let keep_place_s = t.keep_place_s;
            rotation_tiers.insert(
                name,
                RotationTier {
                    max_cycle_wait_s,
                    keep_place_s,
                },
            );
        }

        let config = SessionSchedulerConfig {
            service_levels: BTreeMap::new(),
            long_prompt_tokens: LONG_PROMPT_TOKENS,
            default_class,
            admission: Admission {
                identity: Identity { default_tier },
                tenant_tiers,
                targets,
                checks: Checks {
                    kv_aware: KvAware {
                        hot_share: advanced.hot_share.unwrap_or(HOT_SHARE),
                        total_headroom: advanced.total_headroom.unwrap_or(TOTAL_HEADROOM),
                        shared_pool: engine_and_cache.shared_pool()?,
                    },
                    compute_budget: ComputeBudget {
                        decode_headroom: advanced.decode_headroom.unwrap_or(DECODE_HEADROOM),
                        step_table: Some(speed_table.load()?),
                        rate_rule: RateRule { thresholds },
                        queue_model: QueueModelConfig {
                            budget_tokens: engine_and_cache.budget_tokens,
                            long_prefill_tokens: engine_and_cache.long_prefill_tokens,
                            adaptive: engine_and_cache.adaptive,
                        },
                    },
                },
                fairness: Fairness {
                    tier_order,
                    within_tier,
                    wait_limit_s: tiers
                        .iter()
                        .map(|(name, t)| (name.clone(), t.max_wait_s))
                        .collect(),
                    batch_yield,
                    max_requests: advanced.max_requests.unwrap_or(MAX_REQUESTS),
                },
                sessions: Sessions {
                    idle_end_s: advanced.idle_end_s.unwrap_or(IDLE_END_S),
                    idle_seats: IdleSeats::default(),
                },
                rotation_admission: RotationAdmission {
                    tiers: rotation_tiers,
                    admit_below: advanced.admit_below.unwrap_or(ADMIT_BELOW),
                    let_in_on_time: advanced.let_in_on_time.unwrap_or(LET_IN_ON_TIME),
                },
            },
        }
        .with_policy_classes(classes)?;
        config.validate()?;
        for (better, worse) in ranked_apart(&config, &tiers) {
            tracing::warn!(
                target: "session_scheduler",
                better,
                worse,
                "tier_order puts one tier before another, but the class of the other is served \
                 first: it has the tighter slo_ttft_ms, or the same one and an earlier name. \
                 tier_order ranks the tiers of one class"
            );
        }
        Ok(config)
    }
}

/// The pairs of tiers, better first, that the class ranks the other way round.
fn ranked_apart<'a>(
    config: &'a SessionSchedulerConfig,
    tiers: &BTreeMap<String, Tier>,
) -> Vec<(&'a str, &'a str)> {
    let order = &config.admission.fairness.tier_order;
    let rank = |tier: &str| {
        let class = tiers[tier].class.as_ref();
        config.class_rank(class.unwrap_or(&config.default_class))
    };
    let pairs = order.iter().enumerate();
    pairs
        .flat_map(|(at, better)| order[at + 1..].iter().map(move |worse| (better, worse)))
        .filter(|(better, worse)| rank(better) > rank(worse))
        .map(|(better, worse)| (better.as_str(), worse.as_str()))
        .collect()
}

/// The class of the tiers without a goal gives way to the classes with one. `None` when every
/// tier has a goal, none has one, or a tier without one sends a promised class.
fn yielding(
    tiers: &BTreeMap<String, Tier>,
    class_of: impl Fn(&Tier) -> String,
    promised: impl Fn(&str) -> bool,
) -> Result<Option<BatchYield>, ConfigError> {
    let watch = classes(tiers, &class_of, true);
    let mut giving = classes_without_a_goal(tiers, class_of, promised);
    if watch.is_empty() || giving.is_empty() {
        return Ok(None);
    }
    if giving.len() > 1 {
        return Err(invalid(format!(
            "tiers without an on_time goal use more than one class ({}): set advanced.batch_yield",
            giving.join(", ")
        )));
    }
    Ok(Some(BatchYield {
        class: giving.remove(0),
        watch,
    }))
}

/// The classes that only tiers without a goal use, by name.
fn classes_without_a_goal(
    tiers: &BTreeMap<String, Tier>,
    class_of: impl Fn(&Tier) -> String,
    promised: impl Fn(&str) -> bool,
) -> Vec<String> {
    let mut classes = classes(tiers, class_of, false);
    classes.retain(|c| !promised(c));
    classes
}

/// The classes of the tiers with a goal, or of those without one, by name.
fn classes(
    tiers: &BTreeMap<String, Tier>,
    class_of: impl Fn(&Tier) -> String,
    goal: bool,
) -> Vec<String> {
    let with = tiers.values().filter(|t| t.on_time.is_some() == goal);
    let classes: BTreeSet<String> = with.map(class_of).collect();
    classes.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::Value;

    use super::*;

    const T2S20: &str = include_str!("../policies/m1-groups-gb200-dsv41-t2s20.yaml");
    const T8S40: &str = include_str!("../policies/m1-groups-gb200-dsv41-t8s40.yaml");
    /// The 2 s / 20 ms settings written out in full.
    const FULL: &str = include_str!("../tests/data/t2s20-full-settings.yaml");

    /// Load a policy file as the router does, with its parameters edited. The files name their
    /// speed table relative to the crate, where `cargo test` runs.
    fn load(file: &str, edit: impl FnOnce(&mut serde_yaml::Value)) -> Result<Value, String> {
        let classes = crate::config::tests::policy_classes(file);
        let file: serde_yaml::Value = serde_yaml::from_str(file).unwrap();
        let mut parameters = file["request_classifier"]["parameters"].clone();
        edit(&mut parameters);
        let policy: PolicyParameters =
            serde_yaml::from_value(parameters).map_err(|e| e.to_string())?;
        let config = policy.resolve(&classes).map_err(|e| e.to_string())?;
        Ok(serde_json::to_value(config).unwrap())
    }

    fn yaml(text: &str) -> serde_yaml::Value {
        serde_yaml::from_str(text).unwrap()
    }

    /// Every value of `v` by its path. Numbers compare as f64, so 600 equals 600.0.
    fn leaves(at: &str, v: &Value, out: &mut BTreeMap<String, String>) {
        match v {
            Value::Object(map) => {
                for (k, v) in map {
                    leaves(&format!("{at}.{k}"), v, out);
                }
            }
            Value::Null => {}
            Value::Number(n) => {
                out.insert(at.to_owned(), n.as_f64().unwrap().to_string());
            }
            other => {
                out.insert(at.to_owned(), other.to_string());
            }
        }
    }

    /// The short policy resolves to the settings it was tuned with, for the pool sizes of the
    /// three runs: 2+2 workers, the same with a tight pool, and 4+4 workers.
    #[test]
    fn the_short_policy_resolves_to_the_full_settings() {
        for capacity in [610_000_000_u64, 150_000_000, 1_220_000_000] {
            let mut resolved = load(T2S20, |p| {
                p["engine_and_cache"]["capacity_tokens"] = capacity.into()
            })
            .unwrap();
            let mut full: Value = serde_yaml::from_str(FULL).unwrap();
            full["admission"]["checks"]["kv_aware"]["shared_pool"]["capacity_tokens"] =
                capacity.into();
            // Not settings of the full file: the class targets, and the measured table.
            for key in ["service_levels", "long_prompt_tokens"] {
                resolved.as_object_mut().unwrap().remove(key);
            }
            resolved["admission"]["checks"]["compute_budget"]["step_table"] = Value::Null;

            let (mut short_leaves, mut full_leaves) = (BTreeMap::new(), BTreeMap::new());
            leaves("", &resolved, &mut short_leaves);
            leaves("", &full, &mut full_leaves);
            for (path, value) in &full_leaves {
                assert_eq!(short_leaves.get(path), Some(value), "{path}");
            }
            // What the full file left to a default.
            short_leaves.retain(|path, _| !full_leaves.contains_key(path));
            let defaults: Vec<(&str, &str)> = short_leaves
                .iter()
                .map(|(k, v)| (k.strip_prefix(".admission.").unwrap(), v.as_str()))
                .collect();
            assert_eq!(
                defaults,
                [
                    ("fairness.max_requests", "64"),
                    ("rotation_admission.let_in_on_time", "0.9"),
                    ("sessions.idle_seats.any_tier_after_s", "3600"),
                    ("sessions.idle_seats.headroom_high", "0.85"),
                    ("sessions.idle_seats.headroom_low", "0.8"),
                    ("sessions.idle_seats.min_idle_s", "60"),
                    ("tenant_tiers.bronze.floor_seats", "0"),
                    ("tenant_tiers.bronze.kv_reserve", "0"),
                    ("tenant_tiers.gold.gate_share", "1"),
                    ("tenant_tiers.silver.gate_share", "1"),
                    ("tenant_tiers.silver.kv_reserve", "0"),
                ]
            );
        }
    }

    /// A tier without a goal books a quarter of HOT beside a tier with one, and all of it when no
    /// tier has a goal. A written share stands in both.
    #[test]
    fn a_tier_without_a_goal_is_held_back_only_beside_one_with_a_goal() {
        let shares = |goals: bool, written: Option<f64>| {
            let c = load(T2S20, |p| {
                for tier in ["gold", "silver", "bronze"] {
                    let tier = p["tiers"][tier].as_mapping_mut().unwrap();
                    if !goals {
                        tier.remove("on_time");
                    }
                }
                if let Some(share) = written {
                    p["advanced"]["tiers"]["bronze"]["gate_share"] = share.into();
                }
            })
            .unwrap();
            let share = |t: &str| c["admission"]["tenant_tiers"][t]["gate_share"].as_f64();
            ["gold", "silver", "bronze"].map(|t| share(t).unwrap())
        };
        assert_eq!(shares(true, None), [1.0, 1.0, 0.25]);
        assert_eq!(shares(false, None), [1.0; 3]);
        assert_eq!(shares(true, Some(0.5)), [1.0, 1.0, 0.5]);
        assert_eq!(shares(false, Some(0.5)), [1.0, 1.0, 0.5]);
    }

    /// Counts the warnings logged while it is the default subscriber.
    #[derive(Clone, Default)]
    struct Warnings(Arc<AtomicUsize>);

    impl tracing::Subscriber for Warnings {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() == tracing::Level::WARN
        }
        fn event(&self, _: &tracing::Event<'_>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// A better tier whose class has the looser first-token target, or none, waits behind a worse
    /// one.
    #[test]
    fn a_tier_order_that_the_classes_reverse_is_found() {
        // With a single subscriber, tracing may cache another test thread's lack of interest.
        let _second = tracing::Dispatch::new(Warnings::default());
        let found = |classes: [&str; 3]| {
            let mut file: serde_yaml::Value = serde_yaml::from_str(T2S20).unwrap();
            let tiers = &mut file["request_classifier"]["parameters"]["tiers"];
            for (tier, class) in ["gold", "silver", "bronze"].into_iter().zip(classes) {
                tiers[tier]["class"] = class.into();
                tiers[tier].as_mapping_mut().unwrap().remove("on_time");
            }
            let policy: PolicyParameters =
                serde_yaml::from_value(file["request_classifier"]["parameters"].clone()).unwrap();
            let tiers = policy.tiers.clone();
            let classes = crate::config::tests::policy_classes(T2S20);
            let warnings = Warnings::default();
            let config =
                tracing::subscriber::with_default(warnings.clone(), || policy.resolve(&classes))
                    .unwrap();
            let pairs = ranked_apart(&config, &tiers);
            assert_eq!(warnings.0.load(Ordering::Relaxed), pairs.len());
            let pairs = pairs.into_iter();
            pairs.map(|(a, b)| format!("{a}>{b}")).collect::<Vec<_>>()
        };
        assert!(found(["standard", "standard", "best_effort"]).is_empty());
        assert!(found(["standard"; 3]).is_empty());
        assert_eq!(
            found(["best_effort", "standard", "standard"]),
            ["gold>silver", "gold>bronze"]
        );
        assert_eq!(
            found(["standard", "best_effort", "standard"]),
            ["silver>bronze"]
        );
    }

    /// Every policy file in the crate loads: a setting it no longer has is an error.
    #[test]
    fn every_policy_file_in_the_crate_loads() {
        for file in [T2S20, T8S40] {
            load(file, |_| {}).unwrap();
        }
    }

    /// `max_wait_s` bounds the wait between turns, and turns new families away early, only on a
    /// `cycle` tier. A `share` tier's limit does neither, however long it is.
    #[test]
    fn a_share_tier_does_not_cycle_or_refuse_early() {
        let c = load(T2S20, |_| {}).unwrap();
        let fairness = &c["admission"]["fairness"];
        assert_eq!(fairness["wait_limit_s"]["bronze"], 3600.0);
        assert_eq!(fairness["within_tier"]["bronze"]["preset"], "share");
        for key in ["cycle_stops", "max_wait_between_turns_s", "min_seat_s"] {
            assert!(fairness["within_tier"]["bronze"][key].is_null(), "{key}");
        }
        let gated = c["admission"]["rotation_admission"]["tiers"].as_object();
        assert_eq!(gated.unwrap().keys().collect::<Vec<_>>(), ["silver"]);
    }

    /// One `max_wait_s` sets all three limits of a `cycle` tier.
    #[test]
    fn one_max_wait_sets_every_limit_of_a_cycle_tier() {
        let c = load(T2S20, |p| p["tiers"]["silver"]["max_wait_s"] = 120.into()).unwrap();
        let a = &c["admission"];
        assert_eq!(a["fairness"]["wait_limit_s"]["silver"], 120.0);
        assert_eq!(
            a["fairness"]["within_tier"]["silver"]["max_wait_between_turns_s"],
            120.0
        );
        assert_eq!(
            a["rotation_admission"]["tiers"]["silver"]["max_cycle_wait_s"],
            120.0
        );
        assert_eq!(a["fairness"]["wait_limit_s"]["gold"], 180.0);
    }

    /// A tier's defaults follow what the operator wrote for it, not its name.
    #[test]
    fn tier_defaults_do_not_depend_on_the_tier_name() {
        let renamed = T2S20
            .replace("gold:  ", "a1:")
            .replace("silver:", "b2:")
            .replace("bronze:", "c3:")
            .replace("[gold, silver, bronze]", "[a1, b2, c3]");
        let c = load(&renamed, |_| {}).unwrap();
        let a = &c["admission"];
        assert_eq!(a["identity"]["default_tier"], "c3");
        assert_eq!(
            a["fairness"]["tier_order"],
            serde_json::json!(["a1", "b2", "c3"])
        );
        let kept = |t: &str| {
            let t = &a["tenant_tiers"][t];
            (
                t["kv_reserve"].as_f64().unwrap(),
                t["floor_seats"].as_u64().unwrap(),
                t["gate_share"].as_f64().unwrap(),
            )
        };
        assert_eq!(kept("a1"), (0.3, 2, 1.0));
        assert_eq!(kept("b2"), (0.0, 1, 1.0));
        assert_eq!(kept("c3"), (0.0, 0, 0.25));
    }

    /// Always by default (the key is absent); a number reaches the door.
    #[test]
    fn a_tier_keeps_places_always_or_for_the_time_written() {
        let kept = |edit: &dyn Fn(&mut serde_yaml::Value)| {
            let c = load(T2S20, edit).unwrap();
            c["admission"]["rotation_admission"]["tiers"]["silver"]["keep_place_s"].clone()
        };
        assert_eq!(kept(&|_| {}), Value::Null);
        let written = kept(&|p| p["tiers"]["silver"]["keep_place_s"] = 1_800.into());
        assert_eq!(written, 1_800.0);
    }

    #[test]
    fn advanced_settings_replace_the_defaults() {
        let c = load(T2S20, |p| {
            p["advanced"] = yaml(
                "{default_tier: silver, hot_share: 0.8, total_headroom: 0.7, decode_headroom: 0.6, \
                 admit_below: 0.5, let_in_on_time: 0.8, idle_end_s: 60, max_requests: 9, \
                 rate_thresholds: {best_effort: 0.4}, \
                 tiers: {gold: {kv_reserve: 0.1, floor_seats: 5, gate_share: 0.9}}, \
                 rotation_admission_tiers: [bronze]}",
            )
        })
        .unwrap();
        let a = &c["admission"];
        assert_eq!(a["identity"]["default_tier"], "silver");
        assert_eq!(a["checks"]["kv_aware"]["hot_share"], 0.8);
        assert_eq!(a["checks"]["kv_aware"]["total_headroom"], 0.7);
        assert_eq!(a["checks"]["compute_budget"]["decode_headroom"], 0.6);
        assert_eq!(
            a["checks"]["compute_budget"]["rate_rule"]["thresholds"],
            serde_json::json!({"standard": 0.95, "best_effort": 0.4})
        );
        assert_eq!(a["sessions"]["idle_end_s"], 60.0);
        assert_eq!(a["fairness"]["max_requests"], 9);
        let gold = &a["tenant_tiers"]["gold"];
        assert_eq!(
            (
                &gold["kv_reserve"],
                &gold["floor_seats"],
                &gold["gate_share"]
            ),
            (&0.1.into(), &5.into(), &0.9.into())
        );
        // A share tier can refuse early, at its own wait limit.
        assert_eq!(
            a["rotation_admission"],
            serde_json::json!({"tiers": {"bronze": {"max_cycle_wait_s": 3600.0}}, "admit_below": 0.5, "let_in_on_time": 0.8})
        );
    }

    /// No class gives way when every tier has a goal, or when the one without shares its class.
    #[test]
    fn a_class_gives_way_only_when_a_tier_has_no_goal() {
        let yields = |edit: &str| {
            let c = load(T2S20, |p| p["tiers"]["bronze"] = yaml(edit)).unwrap();
            c["admission"]["fairness"]["batch_yield"].clone()
        };
        let promised = "{on_time: 0.5, when_full: share, max_wait_s: 60}";
        assert!(yields(promised).is_null());
        let shares_the_class = "{when_full: share, max_wait_s: 60}";
        assert!(yields(shares_the_class).is_null());
    }

    /// The written order is the only one: the names and the order of the keys in `tiers` never
    /// decide, and the last tier is the default for a request that names none.
    #[test]
    fn the_tier_order_is_the_written_one() {
        for order in [["gold", "silver", "bronze"], ["silver", "bronze", "gold"]] {
            let c = load(T2S20, |p| {
                p["tier_order"] = serde_yaml::to_value(order).unwrap()
            })
            .unwrap();
            assert_eq!(
                c["admission"]["fairness"]["tier_order"],
                serde_json::json!(order)
            );
            assert_eq!(c["admission"]["identity"]["default_tier"], order[2]);
        }
    }

    /// Every tier once: the error names the tier that is missing, repeated or unknown.
    #[test]
    fn a_tier_order_that_is_not_every_tier_once_is_refused() {
        let error = |order: &str| load(T2S20, |p| p["tier_order"] = yaml(order)).unwrap_err();
        for (order, says) in [
            ("[gold, bronze]", "tier_order does not list tier \"silver\""),
            ("[]", "tier_order does not list tier \"bronze\""),
            (
                "[gold, silver, gold, bronze]",
                "tier_order lists tier \"gold\" twice",
            ),
            (
                "[gold, silver, bronze, tin]",
                "tier_order names unknown tier \"tin\"",
            ),
        ] {
            let error = error(order);
            assert!(error.contains(says), "{order}: {error}");
        }
        let error = load(T2S20, |p| {
            p.as_mapping_mut().unwrap().remove("tier_order").unwrap();
        })
        .unwrap_err();
        assert!(error.contains("tier_order"), "{error}");
    }

    /// A file from before `tier_order` fails with what to write instead, also when it has both.
    #[test]
    fn a_file_with_shares_is_told_to_write_an_order() {
        let old = |edit: &dyn Fn(&mut serde_yaml::Value), order: bool| {
            load(T2S20, |p| {
                edit(p);
                if !order {
                    p.as_mapping_mut().unwrap().remove("tier_order").unwrap();
                }
            })
            .unwrap_err()
        };
        for order in [false, true] {
            for (edit, was) in [
                (
                    &(|p: &mut serde_yaml::Value| p["tiers"]["gold"]["share"] = 8.into())
                        as &dyn Fn(&mut serde_yaml::Value),
                    "no `share`",
                ),
                (
                    &|p| p["advanced"] = yaml("{shed_order: [bronze, silver, gold]}"),
                    "no `advanced.shed_order`",
                ),
            ] {
                let error = old(edit, order);
                for part in [was, "best first", "tier_order: [gold, silver, bronze]"] {
                    assert!(error.contains(part), "{part}: {error}");
                }
            }
        }
    }

    /// One class gives way: with two among the tiers without a goal the file must say which, and
    /// the load warns about the other.
    #[test]
    fn a_written_batch_yield_leaves_out_the_other_classes_without_a_goal() {
        let tiers: BTreeMap<String, Tier> = serde_yaml::from_str(
            "gold: {on_time: 0.9, when_full: protect, max_wait_s: 600}\n\
             batch: {class: best_effort, when_full: share, max_wait_s: 60}\n\
             bulk: {class: bulk, when_full: share, max_wait_s: 60}",
        )
        .unwrap();
        let class_of = |t: &Tier| t.class.clone().unwrap_or_else(|| "standard".to_owned());
        let promised = |class: &str| class == "standard";
        assert!(yielding(&tiers, class_of, promised).is_err());
        assert_eq!(
            classes_without_a_goal(&tiers, class_of, promised),
            ["best_effort", "bulk"]
        );
    }

    #[test]
    fn mistakes_in_the_file_are_refused() {
        let error = |edit: &dyn Fn(&mut serde_yaml::Value)| load(T2S20, edit).unwrap_err();
        let has = |error: String, part: &str| assert!(error.contains(part), "{error}");
        has(error(&|p| p["admission"] = yaml("{}")), "admission");
        has(
            error(&|p| p["tiers"]["gold"]["shares"] = 1.into()),
            "shares",
        );
        has(
            error(&|p| p["advanced"] = yaml("{hot_shar: 1}")),
            "hot_shar",
        );
        has(
            error(&|p| p["advanced"] = yaml("{tiers: {platinum: {}}}")),
            "platinum",
        );
        for share in ["0", "-0.5", "1.5", "25", ".nan"] {
            let tiers = format!("{{tiers: {{bronze: {{gate_share: {share}}}}}}}");
            has(
                error(&|p| p["advanced"] = yaml(&tiers)),
                "bronze.gate_share must be in (0, 1]",
            );
        }
        has(
            error(&|p| p["advanced"] = yaml("{rotation_admission_tiers: [platinum]}")),
            "platinum",
        );
        has(
            error(&|p| p["tiers"]["gold"]["cycle_stops"] = 4.into()),
            "when_full: cycle",
        );
        has(
            error(&|p| p["tiers"]["gold"]["keep_place_s"] = 600.into()),
            "keep_place_s needs",
        );
        has(
            error(&|p| p["tiers"]["silver"]["keep_place_s"] = 0.into()),
            "keep_place_s",
        );
        has(
            error(&|p| p["speed_table"] = "no/such/file".into()),
            "no/such/file",
        );
        has(
            error(&|p| p["speed_table"] = yaml("{decode: 1}")),
            "step table",
        );
        has(
            error(&|p| p["engine_and_cache"]["load_tokens_per_s"] = serde_yaml::Value::Null),
            "capacity_tokens and load_tokens_per_s",
        );
    }
}
