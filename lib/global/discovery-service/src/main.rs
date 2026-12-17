// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Global Discovery Service. See `dynamo_global_discovery_service::service`.
//!
//! `--pool-discovery` chooses where pools and routers come from: PoolRelays'
//! registrations (`registrations`), or the EndpointSlices that MCS imports
//! (`mcs`), read by the standard MCS labels or by a known implementation's own
//! names. With registrations, `--registration-storage` keeps them in this
//! process (`memory`, one replica) or in a shared DynamoDB table (`dynamodb`).
//!
//! ```bash
//! cargo run -p dynamo-global-discovery-service -- \
//!     --pool-discovery registrations --router aws-ohio/global-router-0=http://10.42.0.5:50051
//! ```
//!
//! With DynamoDB, here dynamodb-local, which takes any credentials:
//!
//! ```bash
//! AWS_ACCESS_KEY_ID=local AWS_SECRET_ACCESS_KEY=local \
//! cargo run -p dynamo-global-discovery-service -- \
//!     --router aws-ohio/global-router-0=http://10.42.0.5:50051 \
//!     --registration-storage dynamodb --dynamodb-table global-discovery-pools \
//!     --dynamodb-region us-west-2 --dynamodb-endpoint http://localhost:8000 \
//!     --dynamodb-ensure-table
//! ```

use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::builder::{NonEmptyStringValueParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::parser::ValueSource;
use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum};
use dynamo_global_common::{Lease, PoolKey, PoolLocation};
use dynamo_global_discovery_service::backends::dynamodb::{
    ConnectError, DynamoDbConfig, DynamoDbPoolStore,
};
use dynamo_global_discovery_service::backends::kubernetes::{
    ClusterRegions, ExportedService, FrontendService, McsPoolDirectory, McsReplicaDirectory,
};
use dynamo_global_discovery_service::backends::memory::{MemoryPoolStore, StaticReplicaDirectory};
use dynamo_global_discovery_service::backends::routers::RouterStore;
use dynamo_global_discovery_service::pool_discovery::{
    PoolDirectory, PoolRegistrar, RouterReplica, RouterReplicaId,
};
use dynamo_global_discovery_service::service::{self, PoolDiscoveryBackend, Tls};
use kube::Client;
use kube::runtime::watcher::DefaultBackoff;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use url::Url;

/// The longest lease the service grants. `Lease` itself has no upper bound,
/// and the registration storage adds the lease to the current time, which a
/// lease near `u64::MAX` seconds would overflow.
const MAX_LEASE_DURATION_SECS: u64 = 86_400;

/// How long the Kubernetes client waits to connect to the API server, TLS
/// included. kube's default is 30 s.
const KUBE_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// How long the Kubernetes client waits for the API server to answer. Pool
/// discovery from MCS needs this and [`KUBE_CONNECT_TIMEOUT`] to add up to
/// under 90 s, so a server that stops answering shows up as failures; its
/// watches end after 50 s, so a working watch never reaches it. kube's
/// default is 295 s.
const KUBE_READ_TIMEOUT: Duration = Duration::from_secs(75);
const _: () = assert!(KUBE_CONNECT_TIMEOUT.as_secs() + KUBE_READ_TIMEOUT.as_secs() < 90);

/// `--help` headings for the flags that work with only some `--pool-discovery`
/// values. A flag under the heading of another value fails at startup, rather
/// than being ignored.
const WITH_REGISTRATIONS: &str = "With --pool-discovery registrations";
const WITH_MCS: &str = "With --pool-discovery mcs";
/// The `--help` heading for the flags that only `--registration-storage
/// dynamodb` reads. That storage needs `--pool-discovery registrations`, and
/// without it such a flag fails at startup.
const WITH_DYNAMODB: &str = "With --registration-storage dynamodb";

#[derive(Debug, Parser)]
#[command(about = "Serve Global Router pool discovery over HTTP")]
struct Args {
    /// Address to serve on. Use `[::]:8080` on clusters with IPv6 pods.
    #[arg(long, default_value = "0.0.0.0:8080")]
    listen: SocketAddr,
    /// Serve HTTPS with this certificate. Needs `--tls-key-path`.
    #[arg(long, requires = "tls_key_path")]
    tls_cert_path: Option<PathBuf>,
    /// The private key for `--tls-cert-path`.
    #[arg(long, requires = "tls_cert_path")]
    tls_key_path: Option<PathBuf>,
    /// Where the pool and router lists come from.
    #[arg(long, value_enum, default_value_t = PoolDiscovery::Registrations)]
    pool_discovery: PoolDiscovery,
    /// Where registrations are kept.
    #[arg(
        long,
        value_enum,
        default_value_t = RegistrationStorage::Memory,
        help_heading = WITH_REGISTRATIONS
    )]
    registration_storage: RegistrationStorage,
    /// How often a PoolRelay registers again.
    #[arg(long, default_value_t = 5, help_heading = WITH_REGISTRATIONS)]
    heartbeat_interval_secs: u64,
    /// How long a registration lasts. Longer than the heartbeat interval, and
    /// at most a day.
    #[arg(
        long,
        default_value_t = 15,
        value_parser = clap::value_parser!(u64).range(..=MAX_LEASE_DURATION_SECS),
        help_heading = WITH_REGISTRATIONS
    )]
    lease_duration_secs: u64,
    /// A Global Router replica as `<id>=<url>`. Repeat it for each replica.
    #[arg(long = "router", value_parser = parse_router, help_heading = WITH_REGISTRATIONS)]
    routers: Vec<RouterReplica>,
    /// Explicitly enable trusted-network router registration, or keep --router entries.
    #[arg(long, value_enum, default_value_t = RouterDiscovery::Static, help_heading = WITH_REGISTRATIONS)]
    router_discovery: RouterDiscovery,
    /// The DynamoDB table that keeps registrations: 3 to 255 letters, digits,
    /// `_`, `-` or `.`. Needed with `--registration-storage dynamodb`.
    #[arg(
        long,
        value_parser = parse_dynamodb_table,
        help_heading = WITH_DYNAMODB
    )]
    dynamodb_table: Option<String>,
    /// The region of the DynamoDB table (replica) to use. By default the AWS
    /// SDK's: `AWS_REGION`, then the shared config.
    #[arg(
        long,
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_DYNAMODB
    )]
    dynamodb_region: Option<String>,
    /// Send DynamoDB requests here instead of to the region's endpoint, for
    /// example to dynamodb-local at `http://localhost:8000`.
    #[arg(long, value_parser = parse_dynamodb_endpoint, help_heading = WITH_DYNAMODB)]
    dynamodb_endpoint: Option<Url>,
    /// How often the service reads the DynamoDB table again. Lists come from
    /// these reads, so this plus the heartbeat interval must be less than the
    /// lease plus the skew: a renewal then shows before its lease runs out.
    #[arg(
        long,
        default_value_t = 2,
        value_parser = clap::value_parser!(u64).range(1..),
        help_heading = WITH_DYNAMODB
    )]
    dynamodb_poll_interval_secs: u64,
    /// Create the DynamoDB table if it does not exist, and turn on its TTL if
    /// it is off. For development: it needs `dynamodb:CreateTable`, and for
    /// TTL `dynamodb:DescribeTimeToLive` and `dynamodb:UpdateTimeToLive`,
    /// without which it warns and starts.
    #[arg(long, help_heading = WITH_DYNAMODB)]
    dynamodb_ensure_table: bool,
    /// How far the clocks of replicas sharing a DynamoDB table may disagree.
    /// A pool stays listed this much longer than its lease. At most a day.
    #[arg(
        long,
        default_value_t = 2,
        value_parser = clap::value_parser!(u64).range(..=MAX_LEASE_DURATION_SECS),
        help_heading = WITH_DYNAMODB
    )]
    lease_skew_secs: u64,
    /// With a DynamoDB Global Table, how long past its lease a pool stays
    /// listed when its last registration was written through another
    /// region's replica, since that region's renewals may be late. Lists are
    /// incomplete meanwhile. 0 drops such a pool when its lease lapses. At
    /// most a day.
    #[arg(
        long,
        default_value_t = 60,
        value_parser = clap::value_parser!(u64).range(..=MAX_LEASE_DURATION_SECS),
        help_heading = WITH_DYNAMODB
    )]
    dynamodb_replication_grace_secs: u64,
    /// Each PoolRelay Service is named `<DGD name><suffix>`. Give a suffix
    /// that starts with `-` after an `=`: `--pool-service-suffix=-relay`.
    #[arg(
        long,
        default_value = "-pool-relay",
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_MCS
    )]
    pool_service_suffix: String,
    /// Each pool's frontend Service is named `<DGD name><suffix>`. Give a
    /// suffix that starts with `-` after an `=`: `--frontend-service-suffix=-web`.
    #[arg(
        long,
        default_value = "-frontend",
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_MCS
    )]
    frontend_service_suffix: String,
    /// The frontend Service's named port for HTTP.
    #[arg(
        long,
        default_value = "http",
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_MCS
    )]
    frontend_port_name: String,
    /// Namespace of the Global Router Service.
    #[arg(
        long,
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_MCS,
        required_if_eq_any = MCS_VALUES
    )]
    router_namespace: Option<String>,
    /// The Global Router Service, exported through MCS. A Service name: 1 to
    /// 63 lowercase letters, digits or `-`, starting and ending with a letter
    /// or digit.
    #[arg(
        long,
        value_parser = NonEmptyStringValueParser::new().try_map(parse_service_name),
        help_heading = WITH_MCS,
        required_if_eq_any = MCS_VALUES
    )]
    router_service: Option<String>,
    /// The router Service's named port for state streams.
    #[arg(
        long,
        value_parser = NonEmptyStringValueParser::new(),
        help_heading = WITH_MCS,
        required_if_eq_any = MCS_VALUES
    )]
    router_port_name: Option<String>,
    /// A pool cluster's region as `<cluster>=<region>`, by the cluster's name in
    /// MCS; repeat it for each cluster. A slice's `topology.kubernetes.io/region`
    /// label comes first. A cluster with neither is listed with its name as the
    /// region.
    #[arg(long = "cluster-region", value_parser = parse_cluster_region, help_heading = WITH_MCS)]
    cluster_regions: Vec<(String, PoolLocation)>,
}

/// The `--pool-discovery` values that read MCS, for clap's
/// `required_if_eq_any`, which compares the values as given, so it needs the
/// deprecated `karmada` too.
const MCS_VALUES: [(&str, &str); 2] = [("pool_discovery", "karmada"), ("pool_discovery", "mcs")];

/// Where the pool and router lists come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PoolDiscovery {
    /// The pools PoolRelays register (`POST /pools`), while their leases
    /// last. Router replicas come from `--router`.
    Registrations,
    /// Pools and router replicas from the EndpointSlices that MCS imports, by
    /// their standard MCS labels or a known implementation's names, and, once
    /// an import names this cluster, its routers from the router Service's own;
    /// no registrations. A pool's region: its `topology.kubernetes.io/region`
    /// label, else its cluster's `--cluster-region`, else the cluster's name.
    Mcs,
    /// Deprecated, and hidden from `--help`: works as `mcs`, which reads the
    /// slices that Karmada imports too. Kept so that 1.8 settings still work.
    #[value(hide = true)]
    Karmada,
}

impl PoolDiscovery {
    fn is_mcs(self) -> bool {
        matches!(self, Self::Mcs | Self::Karmada)
    }

    /// The warning that a deprecated value logs at startup.
    fn deprecation(self) -> Option<&'static str> {
        (self == Self::Karmada).then_some(
            "--pool-discovery karmada is deprecated: it works as --pool-discovery mcs, which \
             reads the EndpointSlices that Karmada imports and those with the standard MCS \
             labels, and both imports where two implementations import the same Services; \
             set --pool-discovery mcs instead. Regions come from the slices' \
             topology.kubernetes.io/region label or --cluster-region",
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RouterDiscovery {
    Static,
    Registrations,
}

/// Where registrations are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RegistrationStorage {
    /// In this process. Run one replica: each keeps only the registrations it
    /// receives.
    Memory,
    /// In the DynamoDB table `--dynamodb-table`, which every replica shares.
    /// As with `memory`, lists are complete one lease after the service
    /// starts.
    Dynamodb,
}

fn parse_router(value: &str) -> Result<RouterReplica, String> {
    let (id, url) = value
        .split_once('=')
        .ok_or("expected <id>=<url>".to_owned())?;
    if id.is_empty() {
        return Err("the replica id is empty".to_owned());
    }
    Ok(RouterReplica {
        replica: RouterReplicaId(id.to_owned()),
        url: http_url(url, "http://10.42.0.5:50051")?,
    })
}

/// `<cluster>=<region>`. The cluster is non-empty, without surrounding
/// whitespace or control characters. The region has a label value's format,
/// as a DynamoPoolRelay's `spec.globalDiscovery.region` does.
fn parse_cluster_region(value: &str) -> Result<(String, PoolLocation), String> {
    let (cluster, region) = value
        .split_once('=')
        .ok_or("expected <cluster>=<region>".to_owned())?;
    if !PoolKey::is_valid_part(cluster) {
        return Err(
            "the cluster must be non-empty, without surrounding whitespace or control characters"
                .to_owned(),
        );
    }
    let rule = "the region must be 1 to 63 letters, digits, `-`, `_` or `.`, beginning and \
                ending with a letter or digit";
    if !is_label_value(region) {
        return Err(rule.to_owned());
    }
    let location = PoolLocation::in_region(region).ok_or(rule.to_owned())?;
    Ok((cluster.to_owned(), location))
}

/// A non-empty Kubernetes label value.
fn is_label_value(value: &str) -> bool {
    let edge = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    value.len() <= 63
        && edge(value.chars().next())
        && edge(value.chars().next_back())
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// A name that a Service can have: a DNS-1123 label, which allows the leading
/// digit that `RelaxedServiceNameValidation` permits. The router watch selects
/// slices by this name, and the API server refuses a selector with a name of
/// over 63 characters, on every retry.
fn parse_service_name(value: String) -> Result<String, String> {
    let allowed = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    let edge = |c: Option<char>| c.is_some_and(allowed);
    let rule = "a Service name has 1 to 63 lowercase letters, digits or `-`, beginning and \
                ending with a letter or digit";
    if value.len() > 63
        || !edge(value.chars().next())
        || !edge(value.chars().next_back())
        || !value.chars().all(|c| allowed(c) || c == '-')
    {
        return Err(rule.to_owned());
    }
    Ok(value)
}

fn parse_dynamodb_endpoint(value: &str) -> Result<Url, String> {
    http_url(value, "http://localhost:8000")
}

/// A name DynamoDB accepts for a table: 3 to 255 letters, digits, `_`, `-`
/// or `.`. DynamoDB refuses any other name on every call, and the startup
/// check would try again forever.
fn parse_dynamodb_table(value: &str) -> Result<String, String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    if !(3..=255).contains(&value.len()) || !value.chars().all(allowed) {
        return Err(
            "a DynamoDB table name has 3 to 255 characters, each a letter, a digit, `_`, `-` \
             or `.`"
                .to_owned(),
        );
    }
    Ok(value.to_owned())
}

/// An http or https URL. Without `http://`, `Url` reads a host such as
/// `localhost:8000` as the scheme, which would fail only later.
fn http_url(value: &str, example: &str) -> Result<Url, String> {
    let url = Url::parse(value).map_err(|error| error.to_string())?;
    if !matches!(url.scheme(), "http" | "https") {
        return Err(format!(
            "expected an http or https URL, such as {example}, not {url}"
        ));
    }
    Ok(url)
}

/// Parses the flags. A flag set under the `--help` heading of another
/// `--pool-discovery` value fails, as clap's own errors do, and so does a
/// flag under [`WITH_DYNAMODB`] without `--registration-storage dynamodb`,
/// which itself needs registrations. A flag left at its default is not
/// refused.
fn parse_args<I, T>(args: I) -> Result<Args, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let mut command = Args::command();
    let matches = command.try_get_matches_from_mut(args)?;
    let parsed = Args::from_arg_matches(&matches)?;
    let (refused, also_refused) = match parsed.pool_discovery {
        PoolDiscovery::Registrations => (WITH_MCS, None),
        PoolDiscovery::Karmada | PoolDiscovery::Mcs => (WITH_REGISTRATIONS, Some(WITH_DYNAMODB)),
    };
    let given = |refuse: &dyn Fn(&clap::Arg) -> bool| {
        command
            .get_arguments()
            .find(|arg| {
                refuse(arg)
                    && matches
                        .value_source(arg.get_id().as_str())
                        .is_some_and(|source| source != ValueSource::DefaultValue)
            })
            .map(|arg| arg.get_long().unwrap_or(arg.get_id().as_str()).to_owned())
    };
    let conflict = if let Some(flag) = given(&|arg| {
        let heading = arg.get_help_heading();
        heading == Some(refused) || (heading.is_some() && heading == also_refused)
    }) {
        Some(format!("--{flag} works only {}", refused.to_lowercase()))
    } else if parsed.registration_storage != RegistrationStorage::Dynamodb {
        given(&|arg| arg.get_help_heading() == Some(WITH_DYNAMODB))
            .map(|flag| format!("--{flag} works only {}", WITH_DYNAMODB.to_lowercase()))
    } else {
        None
    };
    if let Some(message) = conflict {
        return Err(command.error(ErrorKind::ArgumentConflict, message));
    }
    // Checked here rather than by clap, so that with MCS the storage flag is
    // refused for its mode first.
    if parsed.registration_storage == RegistrationStorage::Dynamodb
        && parsed.dynamodb_table.is_none()
    {
        return Err(command.error(
            ErrorKind::MissingRequiredArgument,
            "--registration-storage dynamodb needs --dynamodb-table",
        ));
    }
    if let Err(error) = Lease::new(parsed.heartbeat_interval_secs, parsed.lease_duration_secs) {
        return Err(command.error(
            ErrorKind::ValueValidation,
            format!("check --heartbeat-interval-secs and --lease-duration-secs: {error}"),
        ));
    }
    // Lists come from polls of the DynamoDB table. A pool's renewal must show
    // in one before its lease and the skew run out, or a live pool would drop
    // out of lists between polls.
    if parsed.registration_storage == RegistrationStorage::Dynamodb
        && parsed
            .dynamodb_poll_interval_secs
            .saturating_add(parsed.heartbeat_interval_secs)
            >= parsed
                .lease_duration_secs
                .saturating_add(parsed.lease_skew_secs)
    {
        return Err(command.error(
            ErrorKind::ValueValidation,
            format!(
                "--dynamodb-poll-interval-secs {} plus --heartbeat-interval-secs {} must be less \
                 than --lease-duration-secs {} plus --lease-skew-secs {}: lists come from polls of \
                 the table, and a renewal must show in one before the pool's lease runs out",
                parsed.dynamodb_poll_interval_secs,
                parsed.heartbeat_interval_secs,
                parsed.lease_duration_secs,
                parsed.lease_skew_secs
            ),
        ));
    }
    if parsed.router_discovery == RouterDiscovery::Registrations && !parsed.routers.is_empty() {
        return Err(command.error(
            ErrorKind::ArgumentConflict,
            "--router conflicts with --router-discovery registrations",
        ));
    }
    let mut ids = HashSet::new();
    if let Some(repeated) = parsed
        .routers
        .iter()
        .find(|router| !ids.insert(&router.replica))
    {
        return Err(command.error(
            ErrorKind::ValueValidation,
            format!("--router {} is given twice", repeated.replica.0),
        ));
    }
    let mut clusters = HashSet::new();
    if let Some((repeated, _)) = parsed
        .cluster_regions
        .iter()
        .find(|(cluster, _)| !clusters.insert(cluster))
    {
        return Err(command.error(
            ErrorKind::ValueValidation,
            format!("--cluster-region gives cluster {repeated} twice"),
        ));
    }
    // A Service name must not match both suffixes.
    if parsed.pool_discovery.is_mcs()
        && let Err(error) = frontend_service(&parsed).check(&parsed.pool_service_suffix)
    {
        return Err(command.error(ErrorKind::ArgumentConflict, error));
    }
    Ok(parsed)
}

/// The pool frontend Service that `--frontend-service-suffix` and
/// `--frontend-port-name` describe.
fn frontend_service(args: &Args) -> FrontendService {
    FrontendService {
        suffix: args.frontend_service_suffix.clone(),
        port_name: args.frontend_port_name.clone(),
    }
}

/// The Global Router Service that the `--router-*` flags describe, once all
/// three are given.
fn router_service(args: &Args) -> Option<ExportedService> {
    Some(ExportedService {
        namespace: args.router_namespace.clone()?,
        name: args.router_service.clone()?,
        port_name: args.router_port_name.clone()?,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    dynamo_runtime::logging::init();
    let args = parse_args(std::env::args_os()).unwrap_or_else(|error| error.exit());
    if let Some(warning) = args.pool_discovery.deprecation() {
        tracing::warn!("{warning}");
    }
    // Listen for SIGTERM before building the backend, which may wait for
    // DynamoDB or the Kubernetes API server. As PID 1 in its container, the
    // process would otherwise ignore SIGTERM until then.
    let shutdown = CancellationToken::new();
    cancel_on_signal(shutdown.clone())?;
    let backend = tokio::select! {
        biased;
        () = shutdown.cancelled() => {
            tracing::info!("stopped before the Global Discovery Service started");
            return Ok(());
        }
        backend = async {
            if args.pool_discovery.is_mcs() {
                mcs_backend(&args).await
            } else {
                registrations_backend(&args).await
            }
        } => backend?,
    };
    let listener = TcpListener::bind(args.listen)
        .await
        .with_context(|| format!("bind the Global Discovery listener at {}", args.listen))?;
    tracing::info!(address = %args.listen, "Global Discovery Service listening");

    let tls = args
        .tls_cert_path
        .clone()
        .zip(args.tls_key_path.clone())
        .map(|(cert, key)| Tls { cert, key });
    service::serve(listener, backend, tls, shutdown)
        .await
        .context("serve the Global Discovery Service")
}

fn lease(args: &Args) -> Result<Lease> {
    Lease::new(args.heartbeat_interval_secs, args.lease_duration_secs)
        .context("check --heartbeat-interval-secs and --lease-duration-secs")
}

/// Where registrations go, as `--registration-storage` says.
async fn registration_storage(
    args: &Args,
    lease: Lease,
) -> Result<(Arc<PoolDirectory>, Arc<dyn PoolRegistrar>, Arc<RouterStore>)> {
    match args.registration_storage {
        RegistrationStorage::Memory => {
            let store = Arc::new(MemoryPoolStore::new(lease));
            Ok((store.clone(), store, Arc::new(RouterStore::memory(lease))))
        }
        RegistrationStorage::Dynamodb => {
            let store = connect_dynamodb(lease, dynamodb_config(args)?).await?;
            let routers = Arc::new(store.router_store());
            Ok((store.clone(), store, routers))
        }
    }
}

/// Connects to the DynamoDB table. While the table cannot be checked, as
/// during a DynamoDB or STS outage, or before the table exists, this tries
/// again after a backoff instead of exiting, which would keep the Pod in
/// CrashLoopBackOff after the table is back. Nothing listens meanwhile, so
/// the Pod stays unready. A missing AWS region fails at once.
async fn connect_dynamodb(lease: Lease, config: DynamoDbConfig) -> Result<Arc<DynamoDbPoolStore>> {
    let table = config.table.clone();
    // From 0.8 s, doubling to 30 s, with jitter. It never runs out.
    let mut backoff = DefaultBackoff::default();
    loop {
        match DynamoDbPoolStore::connect(lease, config.clone()).await {
            Ok(store) => return Ok(store),
            Err(ConnectError::Table(error)) => {
                let retry_in = backoff.next().unwrap_or(Duration::from_secs(30));
                tracing::warn!(
                    table,
                    error = %format!("{error:#}"),
                    ?retry_in,
                    "cannot use the DynamoDB table for registrations yet; trying again"
                );
                tokio::time::sleep(retry_in).await;
            }
            Err(error) => {
                return Err(anyhow::Error::new(error)
                    .context(format!("use DynamoDB table {table} for registrations")));
            }
        }
    }
}

/// Pools from registrations; router replicas from `--router`.
async fn registrations_backend(args: &Args) -> Result<PoolDiscoveryBackend> {
    let (pools, registrar, registrations) = registration_storage(args, lease(args)?).await?;
    if args.router_discovery == RouterDiscovery::Registrations {
        return Ok(PoolDiscoveryBackend {
            pools,
            routers: registrations.clone(),
            registrar: Some(registrar),
            router_registrar: Some(registrations),
        });
    }
    if args.routers.is_empty() {
        tracing::warn!(
            "no --router given, so GET /routers lists no Global Router replica for PoolRelays to \
             connect to"
        );
    }
    Ok(PoolDiscoveryBackend {
        pools,
        routers: Arc::new(StaticReplicaDirectory::new(args.routers.clone())),
        registrar: Some(registrar),
        router_registrar: None,
    })
}

/// The DynamoDB flags as the store's configuration.
fn dynamodb_config(args: &Args) -> Result<DynamoDbConfig> {
    let Some(table) = args.dynamodb_table.clone() else {
        bail!("--registration-storage dynamodb needs --dynamodb-table");
    };
    Ok(DynamoDbConfig {
        table,
        region: args.dynamodb_region.clone(),
        endpoint: args.dynamodb_endpoint.clone(),
        poll_interval: Duration::from_secs(args.dynamodb_poll_interval_secs),
        lease_skew: Duration::from_secs(args.lease_skew_secs),
        replication_grace: Duration::from_secs(args.dynamodb_replication_grace_secs),
        ensure_table: args.dynamodb_ensure_table,
    })
}

/// Pools from what MCS imports: a pool is listed while MCS imports a Ready
/// PoolRelay endpoint for it. MCS gives the addresses, and [`ClusterRegions`]
/// the region; routers learn what a pool serves from its PoolRelays' state
/// streams. Router replicas come from the router Service's imports, and, once
/// one names this cluster, from its own slices here. No registrations.
async fn mcs_backend(args: &Args) -> Result<PoolDiscoveryBackend> {
    let Some(router) = router_service(args) else {
        bail!(
            "--pool-discovery mcs needs --router-namespace, --router-service and \
             --router-port-name"
        );
    };
    let client = kubernetes_client()
        .await
        .context("create the Kubernetes client")?;
    let regions = ClusterRegions::new(
        args.cluster_regions
            .iter()
            .cloned()
            .collect::<HashMap<_, _>>(),
    );
    let pools = McsPoolDirectory::new(
        client.clone(),
        args.pool_service_suffix.clone(),
        frontend_service(args),
        regions,
    )
    .context("check --frontend-service-suffix and --pool-service-suffix")?;
    let routers = McsReplicaDirectory::new(client, &router);
    Ok(PoolDiscoveryBackend {
        pools: Arc::new(pools),
        routers: Arc::new(routers),
        registrar: None,
        router_registrar: None,
    })
}

/// A client configured as `Client::try_default` does, from the pod's service
/// account or the local kubeconfig, but with [`KUBE_CONNECT_TIMEOUT`] and
/// [`KUBE_READ_TIMEOUT`].
async fn kubernetes_client() -> Result<Client> {
    let mut config = kube::Config::infer().await?;
    config.connect_timeout = Some(KUBE_CONNECT_TIMEOUT);
    config.read_timeout = Some(KUBE_READ_TIMEOUT);
    // With a kubeconfig, kube also takes a proxy from `HTTPS_PROXY`, ignoring
    // `NO_PROXY`. This build has no proxy support, so the client would fail
    // here; connect to the API server directly instead. Only the host is
    // logged: a proxy URL can hold a password.
    if let Some(proxy) = config.proxy_url.take() {
        tracing::warn!(
            proxy_host = proxy.host(),
            "this build cannot use a proxy, so it connects to the Kubernetes API server directly"
        );
    }
    Ok(Client::try_from(config)?)
}

/// Cancels `shutdown` on SIGTERM or Ctrl-C. Fails at startup if it cannot
/// listen for SIGTERM, so the service never runs without a clean way to stop.
fn cancel_on_signal(shutdown: CancellationToken) -> Result<()> {
    #[cfg(unix)]
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .context("listen for SIGTERM")?;
    tokio::spawn(async move {
        #[cfg(unix)]
        let terminated = terminate.recv();
        #[cfg(not(unix))]
        let terminated = std::future::pending::<Option<()>>();
        tokio::select! {
            // If Ctrl-C cannot be watched, SIGTERM still stops the service.
            Ok(()) = tokio::signal::ctrl_c() => {}
            _ = terminated => {}
        }
        shutdown.cancel();
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_registration_is_explicit_and_excludes_static_and_mcs_sources() {
        let parsed = parse_args(["gds", "--router-discovery", "registrations"]).unwrap();
        assert_eq!(parsed.router_discovery, RouterDiscovery::Registrations);
        assert_eq!(
            parse_args(["gds"]).unwrap().router_discovery,
            RouterDiscovery::Static
        );
        assert!(parse_args(["gds", "--router-discovery", "registrations", ROUTER]).is_err());
        assert!(parse_args(mcs(&["--router-discovery", "registrations"])).is_err());
    }

    const ROUTER: &str = "--router=aws-ohio/global-router-0=http://10.42.0.5:50051";

    /// `--pool-discovery mcs` with the router flags it needs, then `extra`.
    fn mcs<'a>(extra: &[&'a str]) -> Vec<&'a str> {
        let mut args = vec![
            "gds",
            "--pool-discovery",
            "mcs",
            "--router-namespace",
            "global-discovery",
            "--router-service",
            "global-router",
            "--router-port-name",
            "http",
        ];
        args.extend_from_slice(extra);
        args
    }

    /// `args` fail because `--{flag}` works only with `--pool-discovery {values}`.
    fn assert_refused(args: &[&str], flag: &str, values: &str) {
        let error = parse_args(args.iter().copied()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ArgumentConflict, "{error}");
        let reason = format!("--{flag} works only with --pool-discovery {values}");
        assert!(error.to_string().contains(&reason), "{error}");
    }

    #[test]
    fn pools_come_from_registrations_kept_in_memory_by_default() {
        let args = parse_args(["gds"]).unwrap();
        assert_eq!(args.pool_discovery, PoolDiscovery::Registrations);
        assert_eq!(args.registration_storage, RegistrationStorage::Memory);
    }

    #[test]
    fn every_flag_says_what_it_works_with() {
        // The flags that work with every --pool-discovery value and either
        // storage. Any other flag needs one of the three headings, which
        // `parse_args` enforces.
        const EVERY_VALUE: &[&str] = &[
            "listen",
            "tls_cert_path",
            "tls_key_path",
            "pool_discovery",
            "help",
        ];
        for arg in Args::command().get_arguments() {
            let id = arg.get_id().as_str();
            let headed = matches!(
                arg.get_help_heading(),
                Some(WITH_REGISTRATIONS | WITH_MCS | WITH_DYNAMODB)
            );
            assert_ne!(
                EVERY_VALUE.contains(&id),
                headed,
                "--{id}: list it in EVERY_VALUE or give it one of the headings"
            );
        }
    }

    #[test]
    fn mcs_needs_the_router_service() {
        let error = parse_args(["gds", "--pool-discovery", "mcs"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{error}");
        let all = mcs(&[]);
        assert!(parse_args(all.clone()).is_ok());
        for flag in [
            "--router-namespace",
            "--router-service",
            "--router-port-name",
        ] {
            let mut args = all.clone();
            let at = args.iter().position(|arg| *arg == flag).unwrap();
            args.drain(at..at + 2);
            let error = parse_args(args).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{error}");
            assert!(error.to_string().contains(flag), "{error}");
        }
    }

    #[test]
    fn a_flag_for_another_pool_discovery_fails() {
        assert!(parse_args(["gds", ROUTER]).is_ok());
        assert_refused(&mcs(&[ROUTER]), "router", "registrations");
        assert_refused(
            &["gds", "--router-service", "global-router"],
            "router-service",
            "mcs",
        );
        assert_refused(
            &["gds", "--frontend-service-suffix=-web"],
            "frontend-service-suffix",
            "mcs",
        );
        assert_refused(
            &["gds", "--cluster-region=east=us-east-2"],
            "cluster-region",
            "mcs",
        );
        // With MCS the service takes no registrations, so it keeps none.
        for flags in [
            &["--registration-storage", "memory"][..],
            &["--registration-storage", "dynamodb"],
            &["--heartbeat-interval-secs", "5"],
            &["--lease-duration-secs", "30"],
            &["--dynamodb-table", "pools"],
            &["--lease-skew-secs", "3"],
        ] {
            assert_refused(&mcs(flags), &flags[0][2..], "registrations");
        }
        // Flags left at their defaults are not refused, whatever their heading.
        assert!(parse_args(mcs(&[])).is_ok());
    }

    #[test]
    fn cluster_regions_are_checked_when_parsed() {
        let longest = format!("aws-texas={}", "a".repeat(63));
        let args = parse_args(mcs(&[
            "--cluster-region",
            "aws-ohio=us-east-2",
            "--cluster-region=aws-west=us_west.2",
            "--cluster-region",
            &longest,
        ]))
        .unwrap();
        let regions = args
            .cluster_regions
            .iter()
            .map(|(cluster, location)| (cluster.as_str(), location.region.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(
            regions,
            [
                ("aws-ohio", "us-east-2"),
                ("aws-west", "us_west.2"),
                ("aws-texas", &longest["aws-texas=".len()..]),
            ]
        );
        // A region has a label value's format, as the DynamoPoolRelay's does.
        let too_long = format!("aws-ohio={}", "a".repeat(64));
        for value in [
            "aws-ohio",
            "=us-east-2",
            "aws-ohio=",
            "aws-ohio= us-east-2",
            "aws-ohio=us east-2",
            "aws-ohio=-us-east-2",
            "aws-ohio=us-east-2.",
            "aws-ohio=us/east-2",
            "aws-ohio=us-éast-2",
            &too_long,
        ] {
            let error = parse_args(mcs(&["--cluster-region", value])).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{value}: {error}");
        }
        let twice = [
            "--cluster-region=aws-ohio=us-east-2",
            "--cluster-region=aws-ohio=us-east-1",
        ];
        let error = parse_args(mcs(&twice)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation, "{error}");
    }

    /// `--registration-storage dynamodb --dynamodb-table pools`, then `extra`.
    fn dynamodb<'a>(extra: &[&'a str]) -> Vec<&'a str> {
        let mut args = vec![
            "gds",
            "--registration-storage",
            "dynamodb",
            "--dynamodb-table",
            "pools",
        ];
        args.extend_from_slice(extra);
        args
    }

    #[test]
    fn dynamodb_needs_a_table_and_has_defaults() {
        let error = parse_args(["gds", "--registration-storage", "dynamodb"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{error}");
        assert!(error.to_string().contains("--dynamodb-table"), "{error}");

        let args = parse_args(dynamodb(&[])).unwrap();
        assert_eq!(args.registration_storage, RegistrationStorage::Dynamodb);
        assert_eq!(
            dynamodb_config(&args).unwrap(),
            DynamoDbConfig {
                table: "pools".to_owned(),
                region: None,
                endpoint: None,
                poll_interval: Duration::from_secs(2),
                lease_skew: Duration::from_secs(2),
                replication_grace: Duration::from_secs(60),
                ensure_table: false,
            }
        );
        assert_eq!(
            dynamodb_config(&args).unwrap(),
            DynamoDbConfig::new("pools")
        );
    }

    #[test]
    fn dynamodb_flags_set_the_store() {
        let flags = [
            "--registration-storage",
            "dynamodb",
            "--dynamodb-table",
            "pools",
            "--dynamodb-region",
            "us-east-2",
            "--dynamodb-endpoint",
            "http://localhost:8000",
            "--dynamodb-poll-interval-secs",
            "1",
            "--dynamodb-ensure-table",
            "--lease-skew-secs",
            "0",
            "--dynamodb-replication-grace-secs",
            "30",
        ];
        let mut args = vec!["gds"];
        args.extend_from_slice(&flags);
        let parsed = parse_args(args).unwrap();
        assert_eq!(
            dynamodb_config(&parsed).unwrap(),
            DynamoDbConfig {
                table: "pools".to_owned(),
                region: Some("us-east-2".to_owned()),
                endpoint: Some(Url::parse("http://localhost:8000").unwrap()),
                poll_interval: Duration::from_secs(1),
                lease_skew: Duration::ZERO,
                replication_grace: Duration::from_secs(30),
                ensure_table: true,
            }
        );
        assert!(parse_args(dynamodb(&["--dynamodb-poll-interval-secs", "0"])).is_err());
    }

    #[test]
    fn dynamodb_flags_are_checked_when_parsed() {
        // Without `http://`, a host would be read as the URL's scheme, and
        // the SDK would fail only later.
        for endpoint in ["localhost", "localhost:8000", "dynamodb-local:8000"] {
            let error = parse_args(dynamodb(&["--dynamodb-endpoint", endpoint])).unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::ValueValidation,
                "{endpoint}: {error}"
            );
        }
        assert!(
            parse_args(dynamodb(&[
                "--dynamodb-endpoint",
                "https://dynamodb.local:8000"
            ]))
            .is_ok()
        );
        // An empty region is a usage error. It would otherwise pass the SDK's
        // "no region" check.
        let error = parse_args(dynamodb(&["--dynamodb-region="])).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidValue, "{error}");
        // So is a table name that DynamoDB refuses, which the startup check
        // would retry forever.
        let long = "t".repeat(256);
        for table in ["", "ab", "my pools", "pools/v1", long.as_str()] {
            let args = [
                "gds",
                "--registration-storage",
                "dynamodb",
                "--dynamodb-table",
                table,
            ];
            let error = parse_args(args).unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::ValueValidation,
                "{table:?}: {error}"
            );
        }
        let table = "global-discovery_pools.v1";
        let args = [
            "gds",
            "--registration-storage",
            "dynamodb",
            "--dynamodb-table",
            table,
        ];
        assert_eq!(
            parse_args(args).unwrap().dynamodb_table.as_deref(),
            Some(table)
        );
    }

    #[test]
    fn a_dynamodb_flag_needs_dynamodb() {
        for flag in [
            &["--dynamodb-table", "pools"][..],
            &["--dynamodb-region", "us-east-2"],
            &["--dynamodb-endpoint", "http://localhost:8000"],
            &["--dynamodb-poll-interval-secs", "1"],
            &["--dynamodb-ensure-table"],
            &["--lease-skew-secs", "3"],
            &["--dynamodb-replication-grace-secs", "30"],
        ] {
            let mut args = vec!["gds"];
            args.extend_from_slice(flag);
            let error = parse_args(args).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ArgumentConflict, "{error}");
            let reason = format!(
                "{} works only with --registration-storage dynamodb",
                flag[0]
            );
            assert!(error.to_string().contains(&reason), "{error}");
        }
        // Every DynamoDB flag has the heading, and only those.
        for arg in Args::command().get_arguments() {
            let id = arg.get_id().as_str();
            assert_eq!(
                arg.get_help_heading() == Some(WITH_DYNAMODB),
                id.starts_with("dynamodb_") || id == "lease_skew_secs",
                "{id}"
            );
        }
    }

    #[test]
    fn dynamodb_polls_see_a_renewal_before_its_lease_lapses() {
        // Lists come from polls: a renewal shows within the poll interval
        // plus the heartbeat interval, which must be less than the lease plus
        // the skew (by default 2 + 5 < 15 + 2).
        assert!(parse_args(dynamodb(&["--dynamodb-poll-interval-secs", "11"])).is_ok());
        let error = parse_args(dynamodb(&["--dynamodb-poll-interval-secs", "12"])).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ValueValidation, "{error}");
        assert_eq!(error.exit_code(), 2);
        assert!(
            error
                .to_string()
                .contains("must be less than --lease-duration-secs 15 plus --lease-skew-secs 2"),
            "{error}"
        );
        // More skew leaves room for a slower poll, and a 1 s heartbeat works.
        let slow = [
            "--dynamodb-poll-interval-secs",
            "12",
            "--lease-skew-secs",
            "3",
        ];
        assert!(parse_args(dynamodb(&slow)).is_ok());
        assert!(parse_args(dynamodb(&["--heartbeat-interval-secs", "1"])).is_ok());
    }

    #[test]
    fn service_suffixes_can_start_with_a_hyphen_but_not_be_empty() {
        let args = parse_args(mcs(&[
            "--pool-service-suffix=-pool-gateway",
            "--frontend-service-suffix=-web",
        ]))
        .unwrap();
        assert_eq!(args.pool_service_suffix, "-pool-gateway");
        assert_eq!(args.frontend_service_suffix, "-web");
        // An empty suffix would make every imported Service a pool.
        for empty in ["--pool-service-suffix=", "--frontend-service-suffix="] {
            assert!(parse_args(mcs(&[empty])).is_err());
        }
        // A suffix left out fails, rather than taking the next flag.
        for flag in ["--pool-service-suffix", "--frontend-service-suffix"] {
            let error = parse_args(mcs(&[flag, "--listen=127.0.0.1:18496"])).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidValue, "{flag}: {error}");
        }
    }

    #[test]
    fn the_frontend_and_pool_suffixes_must_differ() {
        // The default PoolRelay suffix, `-pool-relay`, ends with `-relay`.
        let error = parse_args(mcs(&["--frontend-service-suffix=-relay"])).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ArgumentConflict, "{error}");
        assert_eq!(error.exit_code(), 2);
        assert!(parse_args(mcs(&["--frontend-service-suffix=-web"])).is_ok());
    }

    #[test]
    fn frontend_port_name_cannot_be_empty() {
        let error = parse_args(mcs(&["--frontend-port-name="])).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidValue, "{error}");
    }

    #[test]
    fn router_flags_cannot_be_empty() {
        for flag in [
            "--router-namespace",
            "--router-service",
            "--router-port-name",
        ] {
            let mut args = mcs(&[]);
            let at = args.iter().position(|arg| *arg == flag).unwrap();
            args[at + 1] = "";
            let error = parse_args(args).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidValue, "{flag}: {error}");
        }
    }

    #[test]
    fn the_router_service_must_be_a_name_that_a_service_can_have() {
        let longest = "r".repeat(63);
        let longer = "r".repeat(64);
        // With `=`, so that clap takes `-router` as the value, not a flag.
        let parsed = |name: &str| {
            let flag = format!("--router-service={name}");
            let mut args = mcs(&[]);
            let at = args
                .iter()
                .position(|arg| *arg == "--router-service")
                .unwrap();
            args.splice(at..at + 2, [flag.as_str()]);
            parse_args(args)
        };
        for name in ["global-router", "0-router", longest.as_str()] {
            assert!(parsed(name).is_ok(), "{name}");
        }
        for name in [
            longer.as_str(),
            "Global-Router",
            "global_router",
            "global.router",
            "-router",
            "router-",
        ] {
            let error = parsed(name).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{name}: {error}");
            assert!(
                error.to_string().contains("--router-service"),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn karmada_is_a_hidden_deprecated_name_for_mcs() {
        // Dynamo 1.8 takes `--pool-discovery karmada`, so it still works, as
        // `mcs`, but `--help` names no MCS implementation.
        let shown: Vec<String> = PoolDiscovery::value_variants()
            .iter()
            .filter_map(ValueEnum::to_possible_value)
            .filter(|value| !value.is_hide_set())
            .map(|value| value.get_name().to_owned())
            .collect();
        assert_eq!(shown, ["registrations", "mcs"]);
        let help = Args::command().render_long_help().to_string();
        assert!(!help.to_lowercase().contains("karmada"), "{help}");

        let mut args = mcs(&[]);
        let at = args.iter().position(|arg| *arg == "mcs").unwrap();
        args[at] = "karmada";
        let parsed = parse_args(args.clone()).unwrap();
        assert_eq!(parsed.pool_discovery, PoolDiscovery::Karmada);
        assert!(parsed.pool_discovery.is_mcs());
        // Only the deprecated value warns, and the warning says that both naming
        // schemes are read and where regions come from.
        let warning = PoolDiscovery::Karmada.deprecation().unwrap();
        assert!(warning.contains("set --pool-discovery mcs"), "{warning}");
        assert!(warning.contains("both imports"), "{warning}");
        assert!(warning.contains("--cluster-region"), "{warning}");
        assert_eq!(PoolDiscovery::Mcs.deprecation(), None);
        assert_eq!(PoolDiscovery::Registrations.deprecation(), None);
        // It refuses and needs the flags that `mcs` does.
        args.push(ROUTER);
        assert_refused(&args, "router", "registrations");
        let error = parse_args(["gds", "--pool-discovery", "karmada"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{error}");
    }

    #[test]
    fn a_router_needs_an_http_url() {
        for url in ["http://10.42.0.5:50051", "https://global-router-0.svc:8443"] {
            let router = parse_router(&format!("r0={url}")).unwrap();
            assert_eq!(router.url.as_str(), format!("{url}/"));
        }
        // Without `http://`, a host name would be read as the scheme. An IP
        // address fails to parse at all.
        for url in [
            "localhost:50051",
            "global-router-0.svc:50051",
            "10.42.0.5:50051",
            "mailto:x@y",
        ] {
            assert!(parse_router(&format!("r0={url}")).is_err(), "{url}");
        }
    }

    #[test]
    fn a_bad_lease_or_a_repeated_router_is_a_usage_error() {
        for args in [
            // The default lease is 15 s.
            vec!["gds", "--heartbeat-interval-secs", "20"],
            vec!["gds", "--lease-duration-secs", "0"],
            vec!["gds", ROUTER, ROUTER],
        ] {
            let error = parse_args(args.clone()).unwrap_err();
            assert_eq!(
                error.kind(),
                ErrorKind::ValueValidation,
                "{args:?}: {error}"
            );
            assert_eq!(error.exit_code(), 2, "{args:?}");
        }
    }

    #[test]
    fn a_lease_is_at_most_a_day() {
        let day = MAX_LEASE_DURATION_SECS.to_string();
        assert!(parse_args(["gds", "--lease-duration-secs", &day]).is_ok());
        let longer = (MAX_LEASE_DURATION_SECS + 1).to_string();
        assert!(parse_args(["gds", "--lease-duration-secs", &longer]).is_err());
    }

    #[test]
    fn the_skew_and_the_replication_grace_are_at_most_a_day() {
        // Far larger values would add up to the end of time, and a pool that
        // stopped would stay listed for good.
        let day = MAX_LEASE_DURATION_SECS.to_string();
        let longer = (MAX_LEASE_DURATION_SECS + 1).to_string();
        for flag in ["--lease-skew-secs", "--dynamodb-replication-grace-secs"] {
            assert!(parse_args(dynamodb(&[flag, &day])).is_ok(), "{flag}");
            let error = parse_args(dynamodb(&[flag, &longer])).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{flag}: {error}");
        }
    }
}
