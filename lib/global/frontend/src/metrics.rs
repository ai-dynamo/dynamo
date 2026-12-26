// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Global Frontend's Prometheus metrics, served at `/metrics`.
//!
//! Series are labelled with the pool's name and region, never with anything
//! from the request body: a request's `model` is whatever the client sent,
//! and would mint a series per string. Pool frontends report what needs the
//! stream parsed, such as inter-token latency and token counts.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use axum::http::StatusCode;
use dynamo_global_router::affinity::{AffinityStats, CacheStats};
use dynamo_global_router::{InFlightTracker, Pool, PoolSignals};
use dynamo_metrics::request::generate_log_buckets;
use dynamo_runtime::metrics::prometheus_names::clamp_u64_to_i64;
use prometheus::core::{Collector, Desc};
use prometheus::{
    Histogram, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGaugeVec, Opts, Registry,
    TextEncoder, proto,
};

use crate::PoolSnapshot;

const PREFIX: &str = "dynamo_global_frontend";
const POOL_LABELS: [&str; 2] = ["pool", "region"];
const OCCUPANCY_LABELS: [&str; 3] = ["kind", "pool", "region"];
const OCCUPANCY_HELP: &str = "Pool occupancy as a fraction of capacity (1 is full) used by \
    affinity routing, by kind: slots (in-flight requests over capacity), kv (used KV blocks over \
    total, scaled up proportionally to all adjusted in-flight requests when generating requests \
    are positive and adjusted in-flight exceeds generating, when a fresh complete KV view is \
    available), or load (the fuller of the two)";
const LOAD_KNOWN_HELP: &str = "Whether a fresh Relay serving-load report with request counts and \
    positive capacity is available for a routable pool (1), or affinity treats it as full \
    because its load is unknown (0); unaffected by KV view completeness, and pools removed from \
    the routing snapshot (such as after losing their last live model-ready Relay view) are omitted";
const CAPACITY_HELP: &str = "Pool request concurrency capacity (max_concurrency) that slots \
    occupancy is computed against";
/// `requests_total`'s status for a request the pool sent no response to.
const NO_RESPONSE: &str = "no_response";
/// `requests_total`'s status for a request whose client left before the
/// pool's response headers arrived.
const CANCELLED: &str = "cancelled";

/// Why a request left a pool for another, as `failovers_total` labels it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FailoverReason {
    /// The pool sent no response: it refused the connection, did not accept
    /// it in time, or failed before its response headers.
    NoResponse,
    /// The pool answered 503.
    Unavailable,
    /// The pool answered `--overload-status-code`.
    Overloaded,
}

impl FailoverReason {
    const ALL: [Self; 3] = [Self::NoResponse, Self::Unavailable, Self::Overloaded];

    fn label(self) -> &'static str {
        match self {
            Self::NoResponse => NO_RESPONSE,
            Self::Unavailable => "unavailable",
            Self::Overloaded => "overloaded",
        }
    }
}

/// The Global Frontend's metrics, in a registry of their own.
#[derive(Debug)]
pub struct Metrics {
    registry: Registry,
    /// This process's region, for telling requests kept in it from the rest.
    region: Option<String>,
    tracker: Arc<InFlightTracker>,
    requests: IntCounterVec,
    rejected: IntCounterVec,
    failovers: IntCounterVec,
    response_errors: IntCounterVec,
    time_to_first_byte: HistogramVec,
    duration: HistogramVec,
    in_flight: IntGaugeVec,
    /// Present only with `--router-policy affinity`.
    affinity: Option<AffinityCounters>,
    /// Present only with `--router-policy affinity`.
    pool_load: Option<PoolLoadMetrics>,
    selection: Histogram,
    /// A scrape resets and refills the gauges, so scrapes must not overlap.
    scrape: Mutex<()>,
}

/// Where the affinity path keeps its cumulative counts.
#[derive(Debug)]
struct Sources {
    stats: Arc<AffinityStats>,
    cache: Arc<CacheStats>,
}

/// One exported series: its label value, and where it reads its cumulative
/// count.
type Series = (&'static str, fn(&Sources) -> &AtomicU64);

/// One affinity counter family.
struct Family {
    suffix: &'static str,
    help: &'static str,
    label: &'static str,
    series: &'static [Series],
}

const FAMILIES: [Family; 4] = [
    Family {
        suffix: "affinity_lookups_total",
        help: "Session requests whose affinity lookup found a live pin among the \
               candidates (hit) or not (miss)",
        label: "outcome",
        series: &[
            ("hit", |sources| &sources.stats.hits),
            ("miss", |sources| &sources.stats.misses),
        ],
    },
    // Named after the local router's `dynamo_router_shared_cache_errors_total`.
    // Every session request that routes without affinity counts once.
    Family {
        suffix: "affinity_store_errors_total",
        help: "Session requests that routed without affinity, by why: the store \
               failed (backend), ran out of budget (timeout), kept conflicting \
               (conflict), or was not consulted because the breaker was open \
               (breaker_open)",
        label: "kind",
        series: &[
            ("backend", |sources| &sources.stats.failures),
            ("timeout", |sources| &sources.stats.timeouts),
            ("conflict", |sources| &sources.stats.conflicts),
            ("breaker_open", |sources| &sources.stats.skipped),
        ],
    },
    Family {
        suffix: "affinity_store_writes_total",
        help: "Conditional writes sent to the affinity store, by why: a session \
               without a live pin (create), a session moving pools (move), a pin \
               past half its idle window (refresh), or an undecodable record \
               (repair)",
        label: "reason",
        series: &[
            ("create", |sources| &sources.stats.creates),
            ("move", |sources| &sources.stats.moves),
            ("refresh", |sources| &sources.stats.refreshes),
            ("repair", |sources| &sources.stats.repairs),
        ],
    },
    Family {
        suffix: "affinity_cache_total",
        help: "Session affinity store reads, by whether the in-memory cache \
               answered them, and cache entries invalidated",
        label: "outcome",
        series: &[
            ("hit", |sources| &sources.cache.hits),
            ("miss", |sources| &sources.cache.misses),
            ("invalidation", |sources| &sources.cache.invalidations),
        ],
    },
];

/// The affinity path keeps plain cumulative counters, which a scrape turns
/// into Prometheus counters by adding what has arrived since the last one.
#[derive(Debug)]
struct AffinityCounters {
    sources: Sources,
    /// One per entry of `FAMILIES`, in order.
    families: Vec<IntCounterVec>,
    /// What each series, in `FAMILIES` order, last reported.
    reported: Mutex<Vec<u64>>,
}

impl AffinityCounters {
    /// Adds each series' arrivals since the last call. The caller holds the
    /// scrape lock, so no count is reported twice.
    fn drain(&self) {
        let mut reported = self.reported.lock().unwrap_or_else(PoisonError::into_inner);
        let series = FAMILIES
            .iter()
            .zip(&self.families)
            .flat_map(|(family, counter)| {
                family.series.iter().map(move |series| (counter, series))
            });
        for (index, (counter, (label, count))) in series.enumerate() {
            let current = count(&self.sources).load(Ordering::Relaxed);
            // Saturating: these only ever grow, but a counter must never be
            // handed a negative delta.
            let arrived = current.saturating_sub(reported[index]);
            if arrived > 0 {
                counter.with_label_values(&[label]).inc_by(arrived);
                reported[index] = current;
            }
        }
    }
}

/// Scrape-time collector for per-pool affinity load gauges.
///
/// Builds `MetricFamily` samples directly from structured `(pool, region[, kind])`
/// tuples instead of `prometheus::GaugeVec` so distinct pools whose concatenated
/// label values match (such as `(c/ns/a, bc)` and `(c/ns/ab, c)`) never collide
/// in `prometheus`'s undelimited label hash.
#[derive(Clone, Debug)]
struct PoolLoadCollector {
    descs: Arc<[Desc; 3]>,
    families: Arc<Mutex<Vec<proto::MetricFamily>>>,
}

impl PoolLoadCollector {
    fn new() -> Self {
        let desc = |suffix, help: &str, labels: &[&str]| {
            Desc::new(
                name(suffix),
                help.to_owned(),
                labels.iter().map(|label| (*label).to_owned()).collect(),
                HashMap::new(),
            )
            .expect("metric descriptor is statically valid")
        };
        Self {
            descs: Arc::new([
                desc("pool_occupancy", OCCUPANCY_HELP, &OCCUPANCY_LABELS),
                desc("pool_load_known", LOAD_KNOWN_HELP, &POOL_LABELS),
                desc("pool_capacity", CAPACITY_HELP, &POOL_LABELS),
            ]),
            families: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn set_families(&self, families: Vec<proto::MetricFamily>) {
        *self.families.lock().unwrap_or_else(PoisonError::into_inner) = families;
    }
}

impl Collector for PoolLoadCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.descs.iter().collect()
    }

    fn collect(&self) -> Vec<proto::MetricFamily> {
        std::mem::take(&mut *self.families.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

fn gauge_metric(labels: &[(&str, &str)], value: f64) -> proto::Metric {
    let pairs = labels
        .iter()
        .map(|(key, val)| {
            let mut pair = proto::LabelPair::default();
            pair.set_name((*key).to_owned());
            pair.set_value((*val).to_owned());
            pair
        })
        .collect();
    let mut gauge = proto::Gauge::default();
    gauge.set_value(value);
    let mut metric = proto::Metric::from_label(pairs);
    metric.set_gauge(gauge);
    metric
}

fn gauge_family(
    suffix: &str,
    help: &str,
    metrics: Vec<proto::Metric>,
) -> Option<proto::MetricFamily> {
    if metrics.is_empty() {
        return None;
    }
    let mut family = proto::MetricFamily::default();
    family.set_name(name(suffix));
    family.set_help(help.to_owned());
    family.set_field_type(proto::MetricType::GAUGE);
    family.set_metric(metrics);
    Some(family)
}

/// Per-pool load gauges read from `PoolSignals` at scrape time.
///
/// `refresh` iterates the routing snapshot passed to `Metrics::render`. Under
/// `--relay-view-port` (all pools) or `--pool-relay` (pools with a configured
/// Relay), `RelayGatedPoolCatalog` keeps a pool in that snapshot while any
/// live Relay view reports its model as ready and removes it once it loses its
/// last live, model-ready Relay view, so all three families drop the pool's
/// series instead of reporting `pool_load_known` as `0`.
#[derive(Debug)]
struct PoolLoadMetrics {
    signals: Arc<PoolSignals>,
    collector: PoolLoadCollector,
}

fn disambiguate_pool_label(
    name: &str,
    id: &dynamo_global_common::PoolId,
    region: &str,
    plain: &HashMap<(&str, &str), usize>,
    taken: &HashMap<&str, HashSet<String>>,
) -> String {
    let region_taken = taken.get(region);
    let mut candidate = format!("{name} ({id})");
    let mut suffix = 2_usize;
    while plain.contains_key(&(candidate.as_str(), region))
        || region_taken.is_some_and(|labels| labels.contains(&candidate))
    {
        candidate = format!("{name} ({id}#{suffix})");
        suffix += 1;
    }
    candidate
}

impl PoolLoadMetrics {
    fn refresh(&self, pools: &PoolSnapshot) {
        // Match AffinitySelector's reachability predicate on the routing
        // snapshot: pools without a frontend (or removed by
        // RelayGatedPoolCatalog after losing their last live, model-ready
        // Relay view) cannot receive traffic and drop all three families.
        let mut seen_ids = HashSet::new();
        let reachable = pools
            .pools()
            .iter()
            .filter(|pool| pool.is_reachable() && seen_ids.insert(&pool.id))
            .collect::<Vec<_>>();
        let mut display_counts = HashMap::<(&str, &str), usize>::with_capacity(reachable.len());
        for pool in &reachable {
            *display_counts
                .entry((pool.name.as_str(), pool.location.region.as_str()))
                .or_default() += 1;
        }

        let mut taken: HashMap<&str, HashSet<String>> = HashMap::new();
        let mut occupancy_samples = Vec::new();
        let mut load_known_samples = Vec::new();
        let mut capacity_samples = Vec::new();
        for pool in reachable {
            let region = pool.location.region.as_str();
            let pool_label = if display_counts[&(pool.name.as_str(), region)] > 1 {
                let unique = disambiguate_pool_label(
                    pool.name.as_str(),
                    &pool.id,
                    region,
                    &display_counts,
                    &taken,
                );
                taken.entry(region).or_default().insert(unique.clone());
                Cow::Owned(unique)
            } else {
                Cow::Borrowed(pool.name.as_str())
            };
            let pool_labels = [("pool", pool_label.as_ref()), ("region", region)];
            let Some(occupancy) = self.signals.occupancy(&pool.id) else {
                load_known_samples.push(gauge_metric(&pool_labels, 0.0));
                continue;
            };
            load_known_samples.push(gauge_metric(&pool_labels, 1.0));
            capacity_samples.push(gauge_metric(&pool_labels, occupancy.max_concurrency as f64));
            for (kind, value) in [
                ("load", Some(occupancy.load)),
                ("slots", Some(occupancy.slots)),
                ("kv", occupancy.kv),
            ] {
                if let Some(value) = value {
                    occupancy_samples.push(gauge_metric(
                        &[
                            ("kind", kind),
                            ("pool", pool_label.as_ref()),
                            ("region", region),
                        ],
                        value,
                    ));
                }
            }
        }
        let families = [
            gauge_family("pool_occupancy", OCCUPANCY_HELP, occupancy_samples),
            gauge_family("pool_load_known", LOAD_KNOWN_HELP, load_known_samples),
            gauge_family("pool_capacity", CAPACITY_HELP, capacity_samples),
        ]
        .into_iter()
        .flatten()
        .collect();
        self.collector.set_families(families);
    }
}

/// The time each session request spent in affinity storage, in
/// milliseconds, for [`AffinitySelector::with_store_timer`]. Pass it to
/// [`Metrics::with_affinity`] to export it.
///
/// [`AffinitySelector::with_store_timer`]: dynamo_global_router::AffinitySelector::with_store_timer
pub fn affinity_store_ms() -> Histogram {
    // Named and bucketed like the local router's
    // `dynamo_router_overhead_shared_cache_query_ms`, its own remote lookup on
    // the request path, so the two can share a dashboard.
    Histogram::with_opts(
        HistogramOpts::new(
            name("overhead_affinity_store_ms"),
            "Time each session request spent in affinity storage (lookup, write \
             and retry, up to --affinity-timeout-ms), in milliseconds",
        )
        .buckets(
            prometheus::exponential_buckets(0.01, 3.0, 17).expect("buckets are statically valid"),
        ),
    )
    .expect("metric options are statically valid")
}

impl Metrics {
    /// `region` is the region this process runs in, named as pools name
    /// theirs, which tells requests kept in it from the rest. Without it,
    /// their `local` label is `unknown`. `tracker` is the tracker the Global
    /// Frontend counts its requests in.
    pub fn new(region: Option<String>, tracker: Arc<InFlightTracker>) -> Self {
        let registry = Registry::new();
        let requests = register(
            &registry,
            IntCounterVec::new(
                Opts::new(
                    name("requests_total"),
                    "Requests forwarded to each pool, by the pool's response status, \
                     no_response, or cancelled if the client left first",
                ),
                &["pool", "region", "local", "status"],
            ),
        );
        let rejected = register(
            &registry,
            IntCounterVec::new(
                Opts::new(
                    name("rejected_requests_total"),
                    "Requests answered without a pool, by error type",
                ),
                &["error_type"],
            ),
        );
        let failovers = register(
            &registry,
            IntCounterVec::new(
                Opts::new(
                    name("failovers_total"),
                    "Requests sent on to another pool because the pool before could not \
                     take them, by why: no_response, unavailable (503) or overloaded (the \
                     overload status). Counts once per extra pool tried",
                ),
                &["reason"],
            ),
        );
        for reason in FailoverReason::ALL {
            failovers.with_label_values(&[reason.label()]);
        }
        let response_errors = register(
            &registry,
            IntCounterVec::new(
                Opts::new(
                    name("response_errors_total"),
                    "Successful responses whose body broke off before it ended",
                ),
                &POOL_LABELS,
            ),
        );
        // The buckets are the Dynamo frontend's defaults for time to first
        // token and request duration, so the two can share a dashboard.
        let time_to_first_byte = register(
            &registry,
            HistogramVec::new(
                HistogramOpts::new(
                    name("time_to_first_byte_seconds"),
                    "Time from receiving a request to the first body chunk of its \
                     pool's successful response",
                )
                .buckets(generate_log_buckets(0.001, 480.0, 18)),
                &POOL_LABELS,
            ),
        );
        let duration = register(
            &registry,
            HistogramVec::new(
                HistogramOpts::new(
                    name("request_duration_seconds"),
                    "Time from receiving a request to the end of its pool's successful \
                     response, or to the client leaving",
                )
                .buckets(generate_log_buckets(1.0, 512.0, 10)),
                &POOL_LABELS,
            ),
        );
        let in_flight = register(
            &registry,
            IntGaugeVec::new(
                Opts::new(
                    name("inflight_requests"),
                    "Requests this process has sent to each pool and not yet finished",
                ),
                &POOL_LABELS,
            ),
        );
        // Mirrors the local router's `dynamo_router_overhead_*_ms`. Unlabelled:
        // compare selection paths across runs.
        let selection = register(
            &registry,
            Histogram::with_opts(
                HistogramOpts::new(
                    name("overhead_selection_ms"),
                    "Time to select a pool for a request, in milliseconds",
                )
                .buckets(prometheus::exponential_buckets(0.01, 3.0, 17).expect("valid buckets")),
            ),
        );
        Self {
            registry,
            region,
            tracker,
            requests,
            rejected,
            failovers,
            response_errors,
            time_to_first_byte,
            duration,
            in_flight,
            affinity: None,
            pool_load: None,
            selection,
            scrape: Mutex::new(()),
        }
    }

    /// Exports the affinity path's metrics, including the degraded path:
    /// requests that lost affinity to a storage error, to the deadline, to
    /// conflicts or to an open breaker; why the store was written; how much
    /// of the lookup load the cache absorbed; and `store_ms`, from
    /// [`affinity_store_ms`], the time requests spent in storage.
    pub fn with_affinity(
        mut self,
        stats: Arc<AffinityStats>,
        cache: Arc<CacheStats>,
        store_ms: Histogram,
    ) -> Self {
        let families = FAMILIES
            .iter()
            .map(|family| {
                register(
                    &self.registry,
                    IntCounterVec::new(
                        Opts::new(name(family.suffix), family.help),
                        &[family.label],
                    ),
                )
            })
            .collect();
        register(&self.registry, Ok(store_ms));
        let series = FAMILIES.iter().map(|family| family.series.len()).sum();
        self.affinity = Some(AffinityCounters {
            sources: Sources { stats, cache },
            families,
            reported: Mutex::new(vec![0; series]),
        });
        self
    }

    /// Exports each routable pool's occupancy, load-known flag, and request
    /// concurrency capacity from `signals` at scrape time.
    ///
    /// Samples are built from the routing snapshot rendered at scrape time, so
    /// pools without frontends or gated out by [`crate::RelayGatedPoolCatalog`]
    /// (once a gated pool loses its last live, model-ready Relay view under
    /// `--relay-view-port` or `--pool-relay`) drop all of their series across
    /// the three families rather than reporting `pool_load_known` as `0`.
    /// Calling this again replaces the `PoolSignals` source without
    /// re-registering the families.
    pub fn with_pool_signals(mut self, signals: Arc<PoolSignals>) -> Self {
        if let Some(pool_load) = &mut self.pool_load {
            pool_load.signals = signals;
            return self;
        }
        let collector = PoolLoadCollector::new();
        register(&self.registry, Ok(collector.clone()));
        self.pool_load = Some(PoolLoadMetrics { signals, collector });
        self
    }

    pub(crate) fn selected(&self, started: Instant) {
        self.selection
            .observe(started.elapsed().as_secs_f64() * 1000.0);
    }

    /// Counts a request answered without a pool. `error_type` is one of
    /// `prometheus_names::frontend_service::error_type`.
    pub(crate) fn rejected(&self, error_type: &str) {
        self.rejected.with_label_values(&[error_type]).inc();
    }

    /// Counts a request sent on to another pool for `reason`.
    pub(crate) fn failover(&self, reason: FailoverReason) {
        self.failovers.with_label_values(&[reason.label()]).inc();
    }

    /// Counts a request being sent to `pool` once [`Sending::answered`]
    /// gives the pool's answer, or as cancelled if it drops first: the
    /// client left before the pool's response headers arrived.
    pub(crate) fn sending<'a>(&'a self, pool: &'a Pool) -> Sending<'a> {
        Sending {
            metrics: self,
            pool,
            counted: false,
        }
    }

    fn count(&self, pool: &Pool, status: &str) {
        let local = match &self.region {
            None => "unknown",
            Some(region) if *region == pool.location.region => "true",
            Some(_) => "false",
        };
        self.requests
            .with_label_values(&[&pool.name, &pool.location.region, local, status])
            .inc();
    }

    /// Times a successful response from `pool` to a request received at
    /// `received`.
    pub(crate) fn response(&self, pool: &Pool, received: Instant) -> ResponseMetrics {
        let labels = [pool.name.as_str(), pool.location.region.as_str()];
        ResponseMetrics {
            received,
            first_byte: Some(self.time_to_first_byte.with_label_values(&labels)),
            duration: self.duration.with_label_values(&labels),
            errors: self.response_errors.with_label_values(&labels),
        }
    }

    /// Every family in Prometheus's text format, with each pool in `pools`
    /// read into the gauges now.
    pub(crate) fn render(&self, pools: &PoolSnapshot) -> prometheus::Result<String> {
        let _scrape = self.scrape.lock().unwrap_or_else(PoisonError::into_inner);
        // Pools that left the catalog lose their series.
        self.in_flight.reset();
        for pool in pools.pools() {
            self.in_flight
                .with_label_values(&[&pool.name, &pool.location.region])
                .set(clamp_u64_to_i64(self.tracker.get(&pool.id)));
        }
        if let Some(affinity) = &self.affinity {
            affinity.drain();
        }
        if let Some(pool_load) = &self.pool_load {
            pool_load.refresh(pools);
        }
        TextEncoder::new().encode_to_string(&self.registry.gather())
    }
}

fn name(suffix: &str) -> String {
    format!("{PREFIX}_{suffix}")
}

fn register<M>(registry: &Registry, metric: prometheus::Result<M>) -> M
where
    M: prometheus::core::Collector + Clone + 'static,
{
    let metric = metric.expect("metric options are statically valid");
    registry
        .register(Box::new(metric.clone()))
        .expect("each family is registered once");
    metric
}

/// A request on its way to a pool, counted once (see [`Metrics::sending`]).
#[derive(Debug)]
pub(crate) struct Sending<'a> {
    metrics: &'a Metrics,
    pool: &'a Pool,
    counted: bool,
}

impl Sending<'_> {
    /// Counts the pool's response status, or `None` if it sent no response.
    pub(crate) fn answered(mut self, status: Option<StatusCode>) {
        let status = status.as_ref().map_or(NO_RESPONSE, StatusCode::as_str);
        self.metrics.count(self.pool, status);
        self.counted = true;
    }
}

impl Drop for Sending<'_> {
    fn drop(&mut self) {
        if !self.counted {
            self.metrics.count(self.pool, CANCELLED);
        }
    }
}

/// One successful response's timing: the first chunk is its time to first
/// byte, a failed chunk counts as an error, and dropping it, when the
/// response ends or the client leaves, is its duration.
#[derive(Debug)]
pub(crate) struct ResponseMetrics {
    received: Instant,
    first_byte: Option<Histogram>,
    duration: Histogram,
    errors: IntCounter,
}

impl ResponseMetrics {
    pub(crate) fn chunk<T, E>(&mut self, chunk: &Result<T, E>) {
        match chunk {
            Ok(_) => {
                if let Some(first_byte) = self.first_byte.take() {
                    first_byte.observe(self.received.elapsed().as_secs_f64());
                }
            }
            Err(_) => self.errors.inc(),
        }
    }
}

impl Drop for ResponseMetrics {
    fn drop(&mut self) {
        self.duration.observe(self.received.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use dynamo_global_common::PoolKey;
    use dynamo_global_router::{LoadReport, RelaySource};

    use super::*;

    const RELAY: RelaySource = RelaySource {
        runtime_id: 1,
        incarnation: 1,
    };

    fn sample<'a>(text: &'a str, series: &str) -> Option<&'a str> {
        text.lines()
            .find_map(|line| line.strip_prefix(series)?.strip_prefix(' '))
    }

    fn sample_f64(text: &str, series: &str) -> Option<f64> {
        sample(text, series).map(|value| value.parse().unwrap())
    }

    fn assert_close(actual: Option<f64>, expected: f64, label: &str) {
        let actual = actual.unwrap_or_else(|| panic!("missing series {label}"));
        assert!(
            (actual - expected).abs() < 1e-12,
            "{label}: expected {expected}, got {actual}"
        );
    }

    fn test_pool(cluster: &str, dgd: &str, region: &str) -> Pool {
        let key = PoolKey::new(cluster, "dynamo", dgd).unwrap();
        Pool::new(
            &key,
            "qwen",
            region,
            vec!["http://pool:8000".parse().unwrap()],
        )
    }

    fn fresh_report(in_flight: u64, generating: u64, max_concurrency: Option<u64>) -> LoadReport {
        LoadReport {
            in_flight,
            generating,
            max_concurrency,
            active_prefill_tokens: None,
            window: Duration::from_secs(20),
        }
    }

    #[test]
    fn affinity_counters_render_as_their_increase_since_the_last_scrape() {
        let stats = Arc::new(AffinityStats::default());
        let cache = Arc::new(CacheStats::default());
        let store_ms = affinity_store_ms();
        let metrics = Metrics::new(None, Arc::new(InFlightTracker::new())).with_affinity(
            stats.clone(),
            cache.clone(),
            store_ms.clone(),
        );
        let pools = PoolSnapshot::new(Vec::new());
        stats.hits.fetch_add(3, Ordering::Relaxed);
        stats.timeouts.fetch_add(1, Ordering::Relaxed);
        stats.skipped.fetch_add(2, Ordering::Relaxed);
        stats.refreshes.fetch_add(1, Ordering::Relaxed);
        cache.hits.fetch_add(5, Ordering::Relaxed);
        store_ms.observe(0.5);
        store_ms.observe(20.0);

        let text = metrics.render(&pools).unwrap();
        let expect = [
            (
                r#"dynamo_global_frontend_affinity_lookups_total{outcome="hit"}"#,
                "3",
            ),
            (
                r#"dynamo_global_frontend_affinity_store_errors_total{kind="timeout"}"#,
                "1",
            ),
            (
                r#"dynamo_global_frontend_affinity_store_errors_total{kind="breaker_open"}"#,
                "2",
            ),
            (
                r#"dynamo_global_frontend_affinity_store_writes_total{reason="refresh"}"#,
                "1",
            ),
            (
                r#"dynamo_global_frontend_affinity_cache_total{outcome="hit"}"#,
                "5",
            ),
            (
                "dynamo_global_frontend_overhead_affinity_store_ms_count",
                "2",
            ),
        ];
        for (series, value) in expect {
            assert_eq!(sample(&text, series), Some(value), "{series}");
        }

        // A second scrape adds only what arrived since the first.
        stats.hits.fetch_add(1, Ordering::Relaxed);
        let text = metrics.render(&pools).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_affinity_lookups_total{outcome="hit"}"#
            ),
            Some("4")
        );
    }

    #[test]
    fn pool_occupancy_metrics_match_signals_for_fresh_kv_and_inflight_deltas() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let metrics = Metrics::new(None, in_flight.clone()).with_pool_signals(signals.clone());
        let blue = test_pool("ohio", "blue", "us-east-2");
        let pools = PoolSnapshot::new(vec![blue.clone()]);

        // Without any report yet, load_known is 0 and occupancy/capacity are absent.
        let text = metrics.render(&pools).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("0")
        );
        assert!(!text.contains("dynamo_global_frontend_pool_occupancy"));
        assert!(!text.contains("dynamo_global_frontend_pool_capacity"));

        // Fresh report without a KV view: slots and load are exported, kv is omitted.
        let _before = in_flight.start(&blue.id);
        signals.record_load(&blue.id, RELAY, fresh_report(64, 32, Some(128)));
        let _after = [in_flight.start(&blue.id), in_flight.start(&blue.id)];
        let expected = signals.occupancy(&blue.id).unwrap();
        let text = metrics.render(&pools).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("1")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("128")
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.load,
            "load without kv",
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.slots,
            "slots without kv",
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="kv",pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            None
        );

        // Fresh KV-bound report: kv dominates load, and all three kinds match occupancy().
        signals.record_kv(&blue.id, RELAY, 8000, 16384, Duration::from_secs(20));
        let expected = signals.occupancy(&blue.id).unwrap();
        let text = metrics.render(&pools).unwrap();
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.load,
            "kv-bound load",
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.slots,
            "kv-bound slots",
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="kv",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.kv.unwrap(),
            "kv-bound kv",
        );

        // Overloaded pool (in_flight > max_concurrency): occupancy exceeds 1.0 without clamping.
        signals.record_load(&blue.id, RELAY, fresh_report(192, 64, Some(128)));
        let expected = signals.occupancy(&blue.id).unwrap();
        assert!(expected.slots > 1.0);
        let text = metrics.render(&pools).unwrap();
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.slots,
            "overloaded slots",
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.load,
            "overloaded load",
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pool_occupancy_drops_series_on_missing_capacity_and_stale_reports() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let metrics = Metrics::new(None, in_flight).with_pool_signals(signals.clone());
        let blue = test_pool("ohio", "blue", "us-east-2");
        let pools = PoolSnapshot::new(vec![blue.clone()]);

        // Missing or zero capacity leaves load unknown even when request counts are present.
        for capacity in [None, Some(0)] {
            signals.record_load(&blue.id, RELAY, fresh_report(16, 8, capacity));
            assert_eq!(signals.occupancy(&blue.id), None);
            let text = metrics.render(&pools).unwrap();
            assert_eq!(
                sample(
                    &text,
                    r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
                ),
                Some("0")
            );
            assert!(!text.contains("dynamo_global_frontend_pool_occupancy"));
            assert!(!text.contains("dynamo_global_frontend_pool_capacity"));
        }

        // When only KV expires, kind="kv" disappears while load, slots, and capacity remain.
        let kv_window = Duration::from_secs(1);
        signals.record_load(&blue.id, RELAY, fresh_report(32, 16, Some(64)));
        signals.record_kv(&blue.id, RELAY, 8000, 16384, kv_window);
        let text = metrics.render(&pools).unwrap();
        assert!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="kv",pool="ohio/dynamo/blue",region="us-east-2"}"#
            )
            .is_some()
        );
        tokio::time::advance(kv_window * 4).await;
        let expected = signals.occupancy(&blue.id).unwrap();
        assert_eq!(expected.kv, None);
        let text = metrics.render(&pools).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("1")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("64")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="kv",pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            None
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.slots,
            "slots after kv expiry",
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.load,
            "load after kv expiry",
        );

        // Once the serving-load window expires, load_known becomes 0 and occupancy/capacity clear.
        tokio::time::advance(Duration::from_secs(60)).await;
        assert_eq!(signals.occupancy(&blue.id), None);
        let text = metrics.render(&pools).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("0")
        );
        assert!(!text.contains("dynamo_global_frontend_pool_occupancy"));
        assert!(!text.contains("dynamo_global_frontend_pool_capacity"));
    }

    #[test]
    fn pool_occupancy_tracks_multiple_pools_replica_failover_and_pool_removal() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let metrics = Metrics::new(None, in_flight.clone()).with_pool_signals(signals.clone());
        let blue = test_pool("ohio", "blue", "us-east-2");
        let green = test_pool("oregon", "green", "us-west-2");
        let other = RelaySource {
            runtime_id: 2,
            incarnation: 1,
        };

        // Two pools: blue has two Relay replicas (newer wins), green has no report yet.
        signals.record_load(&blue.id, RELAY, fresh_report(64, 32, Some(128)));
        signals.record_load(&blue.id, other, fresh_report(16, 8, Some(64)));
        let text = metrics
            .render(&PoolSnapshot::new(vec![blue.clone(), green.clone()]))
            .unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("1")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("64")
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            0.25,
            "newer replica load",
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="oregon/dynamo/green",region="us-west-2"}"#
            ),
            Some("0")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="oregon/dynamo/green",region="us-west-2"}"#
            ),
            None
        );

        // Newer replica loses capacity -> metrics fall back atomically to surviving replica.
        signals.record_load(&blue.id, other, fresh_report(16, 8, None));
        let expected = signals.occupancy(&blue.id).unwrap();
        let text = metrics
            .render(&PoolSnapshot::new(vec![blue.clone(), green.clone()]))
            .unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("128")
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="ohio/dynamo/blue",region="us-east-2"}"#,
            ),
            expected.load,
            "fallback replica load",
        );

        // Removing blue from the catalog clears every series for blue without touching green.
        signals.record_load(&green.id, RELAY, fresh_report(10, 10, Some(40)));
        let text = metrics.render(&PoolSnapshot::new(vec![green])).unwrap();
        assert!(!text.contains("ohio/dynamo/blue"));
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="oregon/dynamo/green",region="us-west-2"}"#
            ),
            Some("1")
        );
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="oregon/dynamo/green",region="us-west-2"}"#
            ),
            Some("40")
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="oregon/dynamo/green",region="us-west-2"}"#,
            ),
            0.25,
            "surviving green pool load",
        );

        // Without PoolSignals attached, pool occupancy families are not registered.
        let plain = Metrics::new(None, in_flight.clone())
            .render(&PoolSnapshot::new(vec![blue.clone()]))
            .unwrap();
        assert!(!plain.contains("dynamo_global_frontend_pool_occupancy"));
        assert!(!plain.contains("dynamo_global_frontend_pool_load_known"));
        assert!(!plain.contains("dynamo_global_frontend_pool_capacity"));

        // Calling with_pool_signals a second time swaps the source without panicking.
        let replacement = Arc::new(PoolSignals::new(in_flight.clone()));
        replacement.record_load(&blue.id, RELAY, fresh_report(12, 12, Some(48)));
        let swapped = metrics.with_pool_signals(replacement);
        let text = swapped.render(&PoolSnapshot::new(vec![blue])).unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="ohio/dynamo/blue",region="us-east-2"}"#
            ),
            Some("48")
        );
    }

    #[test]
    fn pool_occupancy_excludes_unreachable_pools_avoids_label_collisions_and_preserves_u64_max() {
        let in_flight = Arc::new(InFlightTracker::new());
        let signals = Arc::new(PoolSignals::new(in_flight.clone()));
        let metrics = Metrics::new(None, in_flight).with_pool_signals(signals.clone());

        // Concatenated `(pool, region)` strings are identical ("c/ns/abc"), which collides
        // under prometheus::GaugeVec's undelimited FNV label hash.
        let pool_a = Pool::new(
            &PoolKey::new("c", "ns", "a").unwrap(),
            "qwen",
            "bc",
            vec!["http://a:8000".parse().unwrap()],
        );
        let pool_ab = Pool::new(
            &PoolKey::new("c", "ns", "ab").unwrap(),
            "qwen",
            "c",
            vec!["http://ab:8000".parse().unwrap()],
        );
        signals.record_load(&pool_a.id, RELAY, fresh_report(16, 8, Some(64)));
        signals.record_kv(&pool_a.id, RELAY, 4000, 16384, Duration::from_secs(20));
        signals.record_load(
            &pool_ab.id,
            RELAY,
            fresh_report(u64::MAX, 1, Some(u64::MAX)),
        );

        let text = metrics
            .render(&PoolSnapshot::new(vec![pool_a.clone(), pool_ab.clone()]))
            .unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="c/ns/a",region="bc"}"#
            ),
            Some("64")
        );
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="c/ns/a",region="bc"}"#,
            ),
            0.25,
            "pool a slots",
        );
        let cap_ab = sample_f64(
            &text,
            r#"dynamo_global_frontend_pool_capacity{pool="c/ns/ab",region="c"}"#,
        )
        .expect("pool ab capacity");
        assert_eq!(cap_ab, u64::MAX as f64);
        assert_close(
            sample_f64(
                &text,
                r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="c/ns/ab",region="c"}"#,
            ),
            1.0,
            "pool ab u64::MAX slots",
        );

        // Losing all frontends drops all three pool-load families even while the
        // catalog entry and fresh Relay report remain.
        let mut unreachable_a = pool_a.clone();
        unreachable_a.frontends.clear();
        let text = metrics
            .render(&PoolSnapshot::new(vec![unreachable_a, pool_ab]))
            .unwrap();
        for series in [
            r#"dynamo_global_frontend_pool_load_known{pool="c/ns/a",region="bc"}"#,
            r#"dynamo_global_frontend_pool_capacity{pool="c/ns/a",region="bc"}"#,
            r#"dynamo_global_frontend_pool_occupancy{kind="load",pool="c/ns/a",region="bc"}"#,
            r#"dynamo_global_frontend_pool_occupancy{kind="slots",pool="c/ns/a",region="bc"}"#,
            r#"dynamo_global_frontend_pool_occupancy{kind="kv",pool="c/ns/a",region="bc"}"#,
        ] {
            assert_eq!(sample(&text, series), None, "{series}");
        }
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_load_known{pool="c/ns/ab",region="c"}"#
            ),
            Some("1")
        );

        // Distinct reachable PoolIds sharing a slash-joined `(pool, region)` display
        // tuple are disambiguated by PoolId so both pools remain observable without
        // emitting duplicate Prometheus label sets; if one becomes unreachable, the
        // surviving pool keeps its plain display label.
        let slash_a = Pool::new(
            &PoolKey::new("x/y", "z", "p").unwrap(),
            "qwen",
            "east",
            vec!["http://sa:8000".parse().unwrap()],
        );
        let slash_b = Pool::new(
            &PoolKey::new("x", "y/z", "p").unwrap(),
            "llama",
            "east",
            vec!["http://sb:8000".parse().unwrap()],
        );
        assert_ne!(slash_a.id, slash_b.id);
        assert_eq!(slash_a.name, slash_b.name);
        signals.record_load(&slash_a.id, RELAY, fresh_report(8, 8, Some(32)));
        signals.record_load(&slash_b.id, RELAY, fresh_report(16, 16, Some(64)));
        let text = metrics
            .render(&PoolSnapshot::new(vec![slash_a.clone(), slash_b.clone()]))
            .unwrap();
        let cap_a = format!(
            r#"dynamo_global_frontend_pool_capacity{{pool="{} ({})",region="east"}}"#,
            slash_a.name, slash_a.id
        );
        let cap_b = format!(
            r#"dynamo_global_frontend_pool_capacity{{pool="{} ({})",region="east"}}"#,
            slash_b.name, slash_b.id
        );
        assert_eq!(sample(&text, &cap_a), Some("32"));
        assert_eq!(sample(&text, &cap_b), Some("64"));
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="x/y/z/p",region="east"}"#,
            ),
            None
        );

        let mut unreachable_slash_a = slash_a.clone();
        unreachable_slash_a.frontends.clear();
        let text = metrics
            .render(&PoolSnapshot::new(vec![
                unreachable_slash_a,
                slash_b.clone(),
            ]))
            .unwrap();
        assert_eq!(
            sample(
                &text,
                r#"dynamo_global_frontend_pool_capacity{pool="x/y/z/p",region="east"}"#,
            ),
            Some("64")
        );
        assert_eq!(sample(&text, &cap_a), None);

        // Plain labels are reserved before disambiguating colliding pools: a third
        // reachable pool whose plain display name equals `"{slash_a.name} ({slash_a.id})"`
        // keeps its plain label while all three pools emit distinct samples.
        let spoof_plain = Pool::new(
            &PoolKey::new("x", "y", format!("z/p ({})", slash_a.id)).unwrap(),
            "mistral",
            "east",
            vec!["http://sc:8000".parse().unwrap()],
        );
        signals.record_load(&spoof_plain.id, RELAY, fresh_report(4, 4, Some(16)));
        let text = metrics
            .render(&PoolSnapshot::new(vec![
                slash_a.clone(),
                slash_b.clone(),
                spoof_plain.clone(),
            ]))
            .unwrap();
        let load_known_count = text
            .lines()
            .filter(|line| line.starts_with("dynamo_global_frontend_pool_load_known{"))
            .count();
        assert_eq!(load_known_count, 3);
        let cap_a_stepped = format!(
            r#"dynamo_global_frontend_pool_capacity{{pool="{} ({}#2)",region="east"}}"#,
            slash_a.name, slash_a.id
        );
        let cap_spoof = format!(
            r#"dynamo_global_frontend_pool_capacity{{pool="{}",region="east"}}"#,
            spoof_plain.name
        );
        assert_eq!(sample(&text, &cap_a_stepped), Some("32"));
        assert_eq!(sample(&text, &cap_b), Some("64"));
        assert_eq!(sample(&text, &cap_spoof), Some("16"));
    }
}
