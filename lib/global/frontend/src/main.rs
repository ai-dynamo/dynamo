// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global Frontend. See `dynamo_global_frontend` and the crate's README.

mod affinity;
mod consistent_hash;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use dynamo_global_common::{
    PoolIdDeriver, PoolKey, RouterRegistration, RouterReplicaId, V1PoolIdDeriver,
};
use dynamo_global_frontend::{
    Metrics, PolicyController, PoolSnapshot, RelayGatedPoolCatalog, affinity_store_ms, app,
    app_with_policy, app_with_selection_core, discover_pools, follow_relays, measure_round_trips,
    serve, serve_relay_views,
};
use dynamo_global_router::{
    AffinitySelector, ConsistentHashSelector, InFlightTracker, LeastInFlightSelector,
    PolicySelector, Pool, PoolSelector, PoolSignals, RoundRobinSelector, SelectionCorePolicy,
    SelectionCoreSelector,
};
use dynamo_runtime::config::environment_names::logging as env_logging;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use url::Url;

/// The log filter without `DYN_LOG`: the router core logs each selection at
/// INFO, which `--use-selection-core` would turn into a line per request.
const DEFAULT_LOG: &str = "info,dynamo_kv_router::scheduling::selector=warn";
/// How often the round trip to each pool is measured.
const ROUND_TRIP_INTERVAL: Duration = Duration::from_secs(30);

/// How each request picks a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RouterPolicy {
    /// Every pool serving the model in turn.
    RoundRobin,
    /// The pool with the fewest of this process's requests in flight.
    LeastInFlight,
    /// Keep each session on one pool, nearest region first, and move it only
    /// for a pool with much more room (see `--headroom-factor`). Reads each
    /// pool's load from its Relay (`--pool-relay`).
    Affinity,
    /// Evaluate dynamic arrival-time routing policies and `virtual_pool_id`
    /// bindings watched live from Global Discovery (`GET /routing-policy`).
    Dynamic,
    /// Highest-Random-Weight (HRW) consistent hashing with adaptive prefix
    /// branch-point detection and bounded-load spillover. Requires no
    /// tokenizer or external affinity store.
    ConsistentHash,
}

#[derive(Parser)]
#[command(about = "Serve the OpenAI API and forward each request to a pool frontend")]
struct Args {
    /// Address to serve HTTP on.
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Accept Relay-initiated presence streams on this port and route only
    /// to pools with a live Relay view. Uses a trusted network, without mTLS.
    #[arg(long)]
    relay_view_port: Option<u16>,
    /// Read candidate pools from Global Discovery and require live Relay views.
    /// Router discovery must use a probe independent of pool availability (such as /live).
    #[arg(long, conflicts_with = "pools", requires = "relay_view_port")]
    global_discovery_url: Option<Url>,
    /// Unique process incarnation (for example a Kubernetes Pod UID).
    #[arg(long, requires_all = ["router_advertise_url", "global_discovery_url", "relay_view_port"])]
    router_replica_id: Option<String>,
    /// Direct address of this replica's Relay receiver, reachable by every PoolRelay.
    #[arg(long, requires_all = ["router_replica_id", "global_discovery_url", "relay_view_port"])]
    router_advertise_url: Option<Url>,
    /// A pool as `<cluster>/<namespace>/<DGD name>=<model>@<frontend URL>`,
    /// where the cluster is the ID the pool's PoolRelay runs with. Separate
    /// several frontend URLs with commas, and repeat the flag for each pool.
    /// The cluster also names the pool's region.
    #[arg(long = "pool", value_parser = parse_pool, required_unless_present = "global_discovery_url")]
    pools: Vec<Pool>,
    /// How long to wait for a pool frontend to accept a connection.
    #[arg(long, default_value_t = 5)]
    connect_timeout_secs: u64,
    #[arg(long, value_enum, default_value_t = RouterPolicy::RoundRobin)]
    router_policy: RouterPolicy,
    /// Select pools through the embedded router core (round-robin only for now).
    #[arg(long)]
    use_selection_core: bool,
    /// The region this process runs in. Affinity prefers it, and metrics
    /// distinguish local requests from requests sent to other regions.
    #[arg(long, required_if_eq("router_policy", "affinity"))]
    region: Option<String>,
    /// A pool's PoolRelay, which streams the pool's load, as
    /// `<cluster>/<namespace>/<DGD name>=<URL>`. Repeat the flag for each pool;
    /// each pool needs a Relay of its own, since a Relay reports the load of
    /// everything it watches as one.
    #[arg(long = "pool-relay", value_parser = parse_pool_relay)]
    pool_relays: Vec<(PoolKey, Url)>,
    /// `affinity`: a request leaves its pool only for one with more than this
    /// many times its spare capacity, or when its pool is full.
    #[arg(long, default_value_t = 2.0)]
    headroom_factor: f64,
    /// `affinity`: how long a session keeps its pool without a request.
    #[arg(long, default_value_t = 1800, value_parser = clap::value_parser!(u64).range(1..))]
    session_idle_secs: u64,
    #[command(flatten)]
    affinity: affinity::AffinityArgs,
    #[command(flatten)]
    consistent_hash: consistent_hash::ConsistentHashArgs,
}

fn parse_key(key: &str) -> Result<PoolKey, String> {
    let [cluster, namespace, dgd] = key.split('/').collect::<Vec<_>>()[..] else {
        return Err(format!(
            "expected <cluster>/<namespace>/<DGD name>, got {key}"
        ));
    };
    PoolKey::new(cluster, namespace, dgd).map_err(|error| error.to_string())
}

fn parse_url(url: &str, what: &str) -> Result<Url, String> {
    let parsed = url
        .parse::<Url>()
        .map_err(|error| format!("{url}: {error}"))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(format!("{what} must be an HTTP(S) URL: {url}"));
    }
    Ok(parsed)
}

fn parse_pool_relay(value: &str) -> Result<(PoolKey, Url), String> {
    let (key, relay) = value
        .split_once('=')
        .ok_or_else(|| format!("expected <cluster>/<namespace>/<DGD name>=<URL>, got {value}"))?;
    let relay = parse_url(relay, "pool relay")?;
    // The Relay client is built without TLS.
    if relay.scheme() != "http" {
        return Err(format!("pool relay must be an http:// URL: {relay}"));
    }
    Ok((parse_key(key)?, relay))
}

/// Gives each pool its Relay. Every Relay must name a configured pool, and
/// no two pools may share one.
fn attach_relays(pools: &mut [Pool], relays: &[(PoolKey, Url)]) -> Result<()> {
    for (key, relay) in relays {
        if pools.iter().any(|pool| pool.relay.as_ref() == Some(relay)) {
            bail!("--pool-relay {relay} is given for two pools; each pool needs its own Relay");
        }
        let id = V1PoolIdDeriver.derive(key);
        let Some(pool) = pools.iter_mut().find(|pool| pool.id == id) else {
            bail!("--pool-relay {relay} names a pool no --pool gives");
        };
        if pool.relay.replace(relay.clone()).is_some() {
            bail!("--pool-relay is given twice for pool {id}");
        }
    }
    Ok(())
}

fn parse_pool(value: &str) -> Result<Pool, String> {
    let shape = || {
        format!("expected <cluster>/<namespace>/<DGD name>=<model>@<URL>[,<URL>...], got {value}")
    };
    let (key, served) = value.split_once('=').ok_or_else(shape)?;
    let (model, frontends) = served.split_once('@').ok_or_else(shape)?;
    if model.trim().is_empty() {
        return Err("pool model must not be empty".to_owned());
    }
    let key = parse_key(key)?;
    let frontends = frontends
        .split(',')
        .map(|url| parse_url(url, "pool frontend"))
        .collect::<Result<Vec<_>, _>>()?;
    // Until pools come from Global Discovery, which reports each pool's
    // region, the cluster names it.
    Ok(Pool::new(&key, model, key.cluster_id(), frontends))
}

fn main() -> Result<()> {
    if std::env::var_os(env_logging::DYN_LOG).is_none() {
        // SAFETY: no other thread has started yet.
        unsafe { std::env::set_var(env_logging::DYN_LOG, DEFAULT_LOG) };
    }
    run()
}

#[tokio::main]
async fn run() -> Result<()> {
    dynamo_runtime::logging::init();
    let mut args = Args::parse();
    let mut ids = HashSet::new();
    if let Some(repeated) = args.pools.iter().find(|pool| !ids.insert(&pool.id)) {
        bail!("--pool {} is given twice", repeated.id);
    }
    attach_relays(&mut args.pools, &args.pool_relays)?;
    if args.relay_view_port.is_some() && !args.pool_relays.is_empty() {
        bail!("--pool-relay cannot be combined with Relay-initiated receiving");
    }
    if !(args.headroom_factor >= 1.0 && args.headroom_factor.is_finite()) {
        bail!("--headroom-factor must be at least 1");
    }
    if !matches!(
        args.router_policy,
        RouterPolicy::Affinity | RouterPolicy::Dynamic
    ) && args.affinity.uses_dynamodb()
    {
        bail!("--affinity-store dynamodb requires --router-policy affinity or dynamic");
    }
    let selection_core_policy = (args.use_selection_core)
        .then(|| selection_core_policy(args.router_policy))
        .transpose()?;

    let registration = args
        .router_replica_id
        .zip(args.router_advertise_url)
        .map(|(replica, url)| RouterRegistration { replica, url });
    if let Some(registration) = &registration {
        registration
            .validate()
            .context("router self-registration")?;
    }
    let shutdown = CancellationToken::new();
    let signal = shutdown.clone();
    tokio::spawn(async move {
        if let Err(error) = shutdown_signal().await {
            tracing::warn!(%error, "shutdown signal handler failed");
        }
        signal.cancel();
    });

    // Keep the explicit catalog sender alive for the static-pool mode.
    let (_catalog, pools) = watch::channel(Arc::new(PoolSnapshot::new(args.pools)));
    let discovery = args
        .global_discovery_url
        .map(|url| {
            dynamo_global_discovery_client::GlobalDiscoveryClient::new(url, Duration::from_secs(5))
        })
        .transpose()?;
    let pools = if let Some(client) = &discovery {
        discover_pools(
            client.clone(),
            Duration::from_secs(5),
            shutdown.child_token(),
        )
    } else {
        pools
    };
    let in_flight = Arc::new(InFlightTracker::new());
    let signals = Arc::new(PoolSignals::new(in_flight.clone()));
    let relay_catalog = if args.relay_view_port.is_some() {
        Some(Arc::new(RelayGatedPoolCatalog::with_signals(
            pools.clone(),
            shutdown.child_token(),
            Some(signals.clone()),
        )))
    } else if !args.pool_relays.is_empty() {
        Some(Arc::new(RelayGatedPoolCatalog::for_subscriptions(
            pools.clone(),
            shutdown.child_token(),
            signals.clone(),
        )))
    } else {
        None
    };
    let receiving = if let Some(port) = args.relay_view_port {
        let listener = tokio::net::TcpListener::bind((args.host.as_str(), port))
            .await
            .context("listen for Relay views")?;
        Some((
            listener,
            Arc::clone(relay_catalog.as_ref().context("missing Relay catalog")?),
        ))
    } else {
        if let Some(catalog) = &relay_catalog {
            tokio::spawn(follow_relays(
                pools.clone(),
                Arc::clone(catalog),
                shutdown.child_token(),
            ));
        }
        None
    };
    let pools = relay_catalog
        .as_ref()
        .map_or(pools, |catalog| catalog.subscribe());
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(args.connect_timeout_secs))
        .build()
        .context("build the pool HTTP client")?;
    let mut metrics = Metrics::new(args.region.clone(), in_flight.clone());
    let replica_id = RouterReplicaId(
        registration
            .as_ref()
            .map_or_else(|| "local/global-frontend".to_owned(), |r| r.replica.clone()),
    );
    let policy_controller = if let Some(client) = &discovery {
        let controller = Arc::new(PolicyController::from_gds(
            replica_id,
            client.clone(),
            Duration::from_secs(5),
            Some(metrics.policy_version_gauge()),
            shutdown.child_token(),
        ));
        controller.load_initial().await;
        Some(controller)
    } else {
        None
    };
    let app = if let Some(policy) = selection_core_policy {
        let selection_core = Arc::new(SelectionCoreSelector::new(policy, in_flight.clone()).await?);
        // Serve the pools the core has applied, from the first snapshot on,
        // or early requests get a 503.
        let (mut applied, reconcile) =
            selection_core.reconcile_catalog(pools, shutdown.child_token());
        // Without it the pools go stale, so shut down when it ends.
        let reconciling = tokio::spawn(reconcile);
        let stop = shutdown.clone();
        tokio::spawn(async move {
            if let Err(error) = reconciling.await {
                tracing::error!(%error, "the pool catalog reconciler failed");
            }
            if !stop.is_cancelled() {
                tracing::error!("the pool catalog reconciler stopped; shutting down");
                stop.cancel();
            }
        });
        applied
            .changed()
            .await
            .context("the router core stopped before applying the first pool snapshot")?;
        app_with_selection_core(applied, selection_core, in_flight, http, metrics)
    } else {
        // Validate consistent-hash CLI bounds up front so invalid flags fail
        // fast regardless of the selected policy.
        let consistent_hash_config = args.consistent_hash.build(args.region.clone())?;
        // Only `affinity` has affinity metrics to export.
        let mut affinity_metrics = None;
        let selector: Arc<dyn PoolSelector> = match args.router_policy {
            RouterPolicy::RoundRobin => Arc::new(RoundRobinSelector::new()),
            RouterPolicy::LeastInFlight => Arc::new(LeastInFlightSelector::new(in_flight.clone())),
            RouterPolicy::Affinity => {
                let region = args.region.clone().context("--region is required")?;
                if args.pool_relays.is_empty() && args.relay_view_port.is_none() {
                    tracing::warn!(
                        "no --pool-relay is given, so affinity knows no pool's load \
                         and keeps each session on its nearest pool"
                    );
                }
                tokio::spawn(measure_round_trips(
                    pools.clone(),
                    signals.clone(),
                    ROUND_TRIP_INTERVAL,
                    shutdown.child_token(),
                ));
                let idle = Duration::from_secs(args.session_idle_secs);
                let (affinity, config, counters) =
                    args.affinity.build(idle, shutdown.child_token()).await?;
                let store_ms = affinity_store_ms();
                let timer = store_ms.clone();
                let selector = Arc::new(
                    AffinitySelector::with_stats(
                        signals,
                        region,
                        args.headroom_factor,
                        affinity,
                        config,
                        counters.affinity.clone(),
                    )
                    .with_store_timer(Box::new(move |elapsed| {
                        timer.observe(elapsed.as_secs_f64() * 1000.0);
                    })),
                );
                affinity_metrics = Some((counters, store_ms));
                selector
            }
            RouterPolicy::Dynamic => {
                tokio::spawn(measure_round_trips(
                    pools.clone(),
                    signals.clone(),
                    ROUND_TRIP_INTERVAL,
                    shutdown.child_token(),
                ));
                let idle = Duration::from_secs(args.session_idle_secs);
                let (affinity, config, counters) =
                    args.affinity.build(idle, shutdown.child_token()).await?;
                let store_ms = affinity_store_ms();
                let policy_rx = policy_controller.as_ref().map_or_else(
                    || watch::channel(None).1,
                    |controller| controller.subscribe_document(),
                );
                let fallback: Arc<dyn PoolSelector> = Arc::new(RoundRobinSelector::new());
                let selector = Arc::new(
                    PolicySelector::new(policy_rx, signals, args.region.clone(), fallback)
                        .with_affinity(affinity, config),
                );
                affinity_metrics = Some((counters, store_ms));
                selector
            }
            RouterPolicy::ConsistentHash => {
                if args.region.is_some() {
                    tokio::spawn(measure_round_trips(
                        pools.clone(),
                        signals.clone(),
                        ROUND_TRIP_INTERVAL,
                        shutdown.child_token(),
                    ));
                }
                Arc::new(ConsistentHashSelector::new(
                    signals,
                    in_flight.clone(),
                    consistent_hash_config,
                ))
            }
        };
        if let Some((counters, store_ms)) = affinity_metrics {
            metrics = metrics.with_affinity(counters.affinity, counters.cache, store_ms);
        }
        if let Some(controller) = policy_controller {
            app_with_policy(pools, selector, in_flight, http, metrics, controller)
        } else {
            app(pools, selector, in_flight, http, metrics)
        }
    };
    let address = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&address)
        .await
        .with_context(|| format!("listen on {address}"))?;
    let _registration = registration.zip(discovery).map(|(registration, client)| {
        dynamo_global_discovery_client::RouterHeartbeat::spawn(
            client,
            registration,
            shutdown.child_token(),
        )
    });
    tracing::info!(%address, "Global Frontend listening");
    if let Some((relay_listener, catalog)) = receiving {
        let http = async {
            serve(listener, app, shutdown.clone()).await;
            shutdown.cancel();
            Ok::<(), anyhow::Error>(())
        };
        let relay = async {
            let result = serve_relay_views(relay_listener, catalog, shutdown.clone()).await;
            shutdown.cancel();
            result.context("serve Relay views")
        };
        tokio::try_join!(http, relay)?;
        Ok(())
    } else {
        serve(listener, app, shutdown).await;
        Ok(())
    }
}

fn selection_core_policy(policy: RouterPolicy) -> Result<SelectionCorePolicy> {
    match policy {
        RouterPolicy::RoundRobin => Ok(SelectionCorePolicy::RoundRobin),
        RouterPolicy::LeastInFlight
        | RouterPolicy::Affinity
        | RouterPolicy::Dynamic
        | RouterPolicy::ConsistentHash => {
            bail!("--use-selection-core supports only --router-policy round-robin for now")
        }
    }
}

async fn shutdown_signal() -> Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};

        let mut terminate = signal(SignalKind::terminate()).context("register SIGTERM handler")?;
        tokio::select! {
            result = tokio::signal::ctrl_c() => result.context("wait for Ctrl-C")?,
            _ = terminate.recv() => {}
        }
    }
    #[cfg(not(unix))]
    tokio::signal::ctrl_c().await.context("wait for Ctrl-C")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_paths_and_multiple_frontends() {
        let pool =
            parse_pool("ohio/dynamo/blue=Qwen/Qwen3@http://blue:8000,https://green:8000").unwrap();
        assert_eq!(pool.model, "Qwen/Qwen3");
        assert_eq!(pool.frontends.len(), 2);
    }

    #[test]
    fn rejects_missing_models_and_non_http_frontends() {
        for value in [
            "ohio/ns/pool=@http://pool:8000",
            "ohio/ns/pool=m@file:///tmp/pool",
            "ohio/ns/pool=m@mailto:user@example.com",
        ] {
            assert!(parse_pool(value).is_err(), "{value}");
        }
    }

    #[test]
    fn parses_pool_relays_and_requires_a_region_for_affinity() {
        let (key, relay) = parse_pool_relay("ohio/dynamo/blue=http://relay:50051").unwrap();
        assert_eq!(key.dgd_name(), "blue");
        assert_eq!(relay.as_str(), "http://relay:50051/");
        assert!(parse_pool_relay("ohio/dynamo=http://relay:50051").is_err());
        assert!(parse_pool_relay("ohio/dynamo/blue=https://relay:50051").is_err());

        // Each pool needs its own Relay.
        let mut pools = ["blue", "green"]
            .map(|dgd| parse_pool(&format!("ohio/dynamo/{dgd}=qwen@http://{dgd}:8000")).unwrap());
        let relays = ["blue", "green"]
            .map(|dgd| parse_pool_relay(&format!("ohio/dynamo/{dgd}=http://relay:50051")).unwrap());
        assert!(attach_relays(&mut pools, &relays).is_err());
        assert!(attach_relays(&mut pools[1..], &relays[1..]).is_ok());

        let pool = "--pool=ohio/dynamo/blue=qwen@http://blue:8000";
        let affinity = ["global-frontend", pool, "--router-policy", "affinity"];
        assert!(Args::try_parse_from(affinity).is_err());
        let args = Args::try_parse_from([&affinity[..], &["--region", "ohio"]].concat()).unwrap();
        assert_eq!(args.router_policy, RouterPolicy::Affinity);
        let args = Args::try_parse_from(["global-frontend", pool]).unwrap();
        assert_eq!(args.router_policy, RouterPolicy::RoundRobin);
    }

    #[test]
    fn router_registration_requires_identity_endpoint_and_discovery() {
        let base = [
            "global-frontend",
            "--global-discovery-url",
            "http://discovery:8080",
            "--relay-view-port",
            "50051",
        ];
        let registration = [
            "--router-replica-id",
            "pod-uid",
            "--router-advertise-url",
            "http://10.0.0.1:50051",
        ];
        assert!(Args::try_parse_from([base.as_slice(), registration.as_slice()].concat()).is_ok());
        assert!(Args::try_parse_from([base.as_slice(), &registration[..2]].concat()).is_err());
        assert!(Args::try_parse_from([base.as_slice(), &registration[2..]].concat()).is_err());
        assert!(Args::try_parse_from([&base[..1], registration.as_slice()].concat()).is_err());
    }

    #[test]
    fn requires_a_pool() {
        assert!(Args::try_parse_from(["global-frontend"]).is_err());
        let discovery = [
            "global-frontend",
            "--global-discovery-url",
            "http://discovery:8080",
        ];
        assert!(Args::try_parse_from(discovery).is_err());
        assert!(
            Args::try_parse_from([&discovery[..], &["--relay-view-port", "50051"]].concat())
                .is_ok()
        );
        assert!(
            Args::try_parse_from(
                [
                    &discovery[..],
                    &[
                        "--relay-view-port",
                        "50051",
                        "--pool",
                        "east/dynamo/blue=qwen@http://pool:8000"
                    ],
                ]
                .concat()
            )
            .is_err()
        );
    }

    #[test]
    fn persistent_affinity_requires_table_and_shared_scope() {
        let base = [
            "global-frontend",
            "--pool=east/dynamo/blue=qwen@http://blue:8000",
            "--router-policy=affinity",
            "--region=east",
            "--affinity-store=dynamodb",
        ];
        assert!(Args::try_parse_from(base).is_err());
        assert!(
            Args::try_parse_from([&base[..], &["--affinity-ddb-table=sessions"]].concat()).is_err()
        );
        assert!(
            Args::try_parse_from([&base[..], &["--affinity-scope=production"]].concat()).is_err()
        );
        let complete = [
            &base[..],
            &[
                "--affinity-ddb-table=sessions",
                "--affinity-scope=production",
                "--affinity-ddb-region=us-east-2",
                "--affinity-ddb-endpoint=http://127.0.0.1:18000",
                "--affinity-consistent-reads=false",
            ],
        ]
        .concat();
        assert!(Args::try_parse_from(&complete).is_ok());
        assert!(
            Args::try_parse_from([&complete[..], &["--affinity-timeout-ms=0"]].concat()).is_err()
        );
        assert!(
            Args::try_parse_from([&complete[..], &["--session-idle-secs=0"]].concat()).is_err()
        );
    }

    #[test]
    fn parses_consistent_hash_policy_and_validates_config() {
        let pool = "--pool=ohio/dynamo/blue=qwen@http://blue:8000";
        let args = Args::try_parse_from([
            "global-frontend",
            pool,
            "--router-policy",
            "consistent-hash",
        ])
        .unwrap();
        assert_eq!(args.router_policy, RouterPolicy::ConsistentHash);
        let cfg = args.consistent_hash.build(args.region.clone()).unwrap();
        assert_eq!(cfg.region, None);
        assert!(cfg.prefix.enabled);

        let args = Args::try_parse_from([
            "global-frontend",
            pool,
            "--router-policy",
            "consistent-hash",
            "--region",
            "ohio",
            "--consistent-hash-bounded-load",
            "0.75",
            "--consistent-hash-chunk-bytes",
            "2048",
            "--consistent-hash-max-depth",
            "8",
            "--consistent-hash-disable-adaptive",
        ])
        .unwrap();
        let cfg = args.consistent_hash.build(args.region.clone()).unwrap();
        assert_eq!(cfg.region.as_deref(), Some("ohio"));
        assert!((cfg.bounded_load_threshold - 0.75).abs() < 1e-12);
        assert_eq!(cfg.prefix.chunk_size, 2048);
        assert_eq!(cfg.prefix.max_depth, 8);
        assert!(!cfg.prefix.enabled);

        let bad = Args::try_parse_from([
            "global-frontend",
            pool,
            "--router-policy",
            "consistent-hash",
            "--consistent-hash-bounded-load",
            "0.0",
        ])
        .unwrap();
        assert!(bad.consistent_hash.build(None).is_err());

        let too_small_chunk = Args::try_parse_from([
            "global-frontend",
            pool,
            "--router-policy",
            "consistent-hash",
            "--consistent-hash-chunk-bytes",
            "1",
        ])
        .unwrap();
        assert!(too_small_chunk.consistent_hash.build(None).is_err());
    }
}
