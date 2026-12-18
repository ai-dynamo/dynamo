// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relay-initiated pool presence updates for the Global Router.

use std::collections::HashSet;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use crate::{
    RelayGatedPoolCatalog, RelayPoolState, RelaySourceKey, RelayStreamGuard, RelayViewMetrics,
};
use dynamo_global_common::grpc::pool_view_frame::Event;
use dynamo_global_common::grpc::pool_view_receiver_server::{
    PoolViewReceiver, PoolViewReceiverServer,
};
use dynamo_global_common::grpc::{
    Hello, MAX_POOL_VIEW_FRAME_BYTES, PoolState, PoolViewFrame, PublishResult,
};
use dynamo_global_common::{PoolId, PoolIdDeriver, PoolKey, V1PoolIdDeriver};
use dynamo_global_router::RelaySource;
use dynamo_pool_relay::wan::grpc::protocol::{
    KvPoolCatalogUpdate, KvPoolLoadUpdate, ServingLoadUpdate, ServingReadinessUpdate,
};
use parking_lot::Mutex;
use prost::Message;
use tokio::net::TcpListener;
use tokio::time::Instant;
use tokio_stream::wrappers::TcpListenerStream;
use tokio_util::sync::CancellationToken;
use tonic::transport::Server;
use tonic::{Request, Response, Status, Streaming};

/// Routing coordinates and replica identity claimed in the first frame.
struct RelayHello {
    pub pool_key: PoolKey,
    pub logical_service: String,
    pub replica_id: String,
    pub incarnation: u64,
}

impl TryFrom<Hello> for RelayHello {
    type Error = Status;

    fn try_from(hello: Hello) -> Result<Self, Self::Error> {
        let key = hello
            .pool_key
            .ok_or_else(|| Status::invalid_argument("missing pool key"))?;
        let pool_key = PoolKey::new(key.cluster_id, key.namespace, key.dgd_name)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        if hello.logical_service.is_empty()
            || hello.logical_service.trim() != hello.logical_service
            || hello.replica_id.is_empty()
            || hello.replica_id.trim() != hello.replica_id
            || hello.logical_service.chars().any(char::is_control)
            || hello.replica_id.chars().any(char::is_control)
            || hello.incarnation == 0
        {
            return Err(Status::invalid_argument("invalid Relay identity"));
        }
        Ok(Self {
            pool_key,
            logical_service: hello.logical_service,
            replica_id: hello.replica_id,
            incarnation: hello.incarnation,
        })
    }
}

/// How long a Relay may stream for a pool, or from an address, that
/// discovery does not list before that is logged. Discovery lists a new
/// pool or Relay well within it.
const UNLISTED_AFTER: Duration = Duration::from_secs(120);

/// More pools than Relays stream for to one router. Past it, the logged pools
/// start over, so Relays that send many keys cannot grow the set.
const MAX_UNLISTED: usize = 4096;

/// The pools Relays stream for that discovery does not list, so they get no
/// traffic. Each is logged once, until it is listed.
#[derive(Default)]
struct UnlistedPools(Mutex<HashSet<PoolKey>>);

impl UnlistedPools {
    /// Logs `key` if `catalog` does not list its pool and it is not logged
    /// already. Returns whether it logged.
    fn check(&self, catalog: &RelayGatedPoolCatalog, key: &PoolKey, pool: &PoolId) -> bool {
        let listed = catalog.has_candidate(pool);
        let mut logged = self.0.lock();
        if listed {
            logged.remove(key);
            return false;
        }
        if logged.contains(key) {
            return false;
        }
        if logged.len() >= MAX_UNLISTED {
            logged.clear();
        }
        logged.insert(key.clone());
        tracing::warn!(
            pool = %key,
            unlisted_secs = UNLISTED_AFTER.as_secs(),
            "a Relay streams this pool's state, but discovery lists no pool with its key, so it \
             gets no traffic. If this router cannot list pools (see its \"cannot list pools\" \
             warnings), that is the cause. Otherwise, with Global Discovery's registrations \
             mode, check that the Relay registers the pool, which needs a region and frontends; \
             with MCS, that the Relay's cluster ID (a DynamoPoolRelay's spec.clusterId) is MCS's \
             name for its cluster, with Karmada the member cluster's name. Without Global \
             Discovery, check that a --pool gives this key"
        );
        true
    }
}

/// Counts in `metrics` when discovery lists PoolRelays for `pool`, but not
/// `relay`, the address that a stream for it comes from. Logs that unless
/// `logged`, then sets it. Returns whether it logged.
fn check_relay(
    catalog: &RelayGatedPoolCatalog,
    metrics: &RelayViewMetrics,
    key: &PoolKey,
    pool: &PoolId,
    relay: IpAddr,
    logged: &mut bool,
) -> bool {
    let Some(listed) = catalog.relay_mismatch(pool, relay) else {
        return false;
    };
    metrics.address_mismatch();
    if std::mem::replace(logged, true) {
        return false;
    }
    let listed: Vec<_> = listed.iter().map(IpAddr::to_string).collect();
    tracing::warn!(
        pool = %key,
        relay = %relay.to_canonical(),
        listed_relays = %listed.join(", "),
        "a Relay streams this pool's state from an address that discovery does not list among the \
         pool's Relays. If that Relay runs in another cluster, its cluster ID (a DynamoPoolRelay's \
         spec.clusterId) names this pool's cluster by mistake, and this router routes that \
         cluster's models to this pool's frontends. Other causes: the MCS implementation lists the \
         Relay Service's IP rather than its pods' addresses, as Submariner's Lighthouse does for a \
         ClusterIP Service; this router's list of pools is out of date, as when it cannot list \
         pools (see its \"cannot list pools\" warnings) or MCS stops updating a cluster; NAT or a \
         proxy between Relays and routers hides their addresses; the Relay connects over IPv6 \
         while its Service is IPv4-only, or the other way round; or the Relay is not Ready, as \
         discovery lists only Ready Relays"
    );
    true
}

struct ReceiverService {
    catalog: Arc<RelayGatedPoolCatalog>,
    unlisted: UnlistedPools,
    metrics: RelayViewMetrics,
    shutdown: CancellationToken,
}

#[tonic::async_trait]
impl PoolViewReceiver for ReceiverService {
    async fn publish(
        &self,
        request: Request<Streaming<PoolViewFrame>>,
    ) -> Result<Response<PublishResult>, Status> {
        let relay = request.remote_addr().map(|peer| peer.ip());
        let mut frames = request.into_inner();
        let first = tokio::select! {
            _ = self.shutdown.cancelled() => return Err(Status::unavailable("receiver shutting down")),
            frame = tokio::time::timeout(Duration::from_secs(5), frames.message()) =>
                frame.map_err(|_| Status::deadline_exceeded("Hello timed out"))??,
        };
        let hello = match first {
            Some(PoolViewFrame {
                event: Some(Event::Hello(hello)),
            }) => RelayHello::try_from(hello)?,
            _ => return Err(Status::invalid_argument("first frame must be Hello")),
        };
        let pool = V1PoolIdDeriver.derive(&hello.pool_key);
        let source = RelaySourceKey {
            pool: pool.clone(),
            service: hello.logical_service.clone(),
            replica: hello.replica_id.clone(),
        };
        let mut stream = self.catalog.open(source);
        let mut listed_check =
            tokio::time::interval_at(Instant::now() + UNLISTED_AFTER, UNLISTED_AFTER);
        // A stream has one Relay, so its address is logged at most once.
        let mut relay_logged = false;
        loop {
            let frame = tokio::select! {
                _ = self.shutdown.cancelled() => return Err(Status::unavailable("receiver shutting down")),
                _ = listed_check.tick() => {
                    self.unlisted.check(&self.catalog, &hello.pool_key, &pool);
                    if let Some(relay) = relay {
                        check_relay(
                            &self.catalog,
                            &self.metrics,
                            &hello.pool_key,
                            &pool,
                            relay,
                            &mut relay_logged,
                        );
                    }
                    continue;
                }
                frame = frames.message() => frame?,
            };
            let Some(frame) = frame else { break };
            apply_frame(&mut stream, &hello, frame)?;
        }
        let accepted_revision = stream
            .accepted_revision()
            .ok_or_else(|| Status::failed_precondition("snapshot required"))?;
        Ok(Response::new(PublishResult { accepted_revision }))
    }
}

fn decode_state(state: PoolState, hello: &RelayHello) -> anyhow::Result<RelayPoolState> {
    let catalog = Arc::new(KvPoolCatalogUpdate::decode(state.catalog)?);
    let readiness = ServingReadinessUpdate::decode(state.readiness)?;
    let identity = catalog
        .relay
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing Relay identity"))?;
    anyhow::ensure!(
        hello.replica_id == identity.drt_instance_id.to_string(),
        "state does not belong to the stream's Relay"
    );
    RelayPoolState::from_updates(
        Arc::clone(&catalog),
        &readiness,
        (!state.serving_load.is_empty())
            .then(|| ServingLoadUpdate::decode(state.serving_load).map(Arc::new))
            .transpose()?,
        (!state.kv_load.is_empty())
            .then(|| KvPoolLoadUpdate::decode(state.kv_load).map(Arc::new))
            .transpose()?,
        RelaySource {
            runtime_id: identity.drt_instance_id,
            incarnation: hello.incarnation,
        },
    )
}

// Keep tonic's status at this RPC boundary, as in the Relay's existing gRPC service.
#[allow(clippy::result_large_err)]
fn apply_frame(
    stream: &mut RelayStreamGuard,
    hello: &RelayHello,
    frame: PoolViewFrame,
) -> Result<(), Status> {
    match frame.event {
        Some(Event::Snapshot(snapshot)) => {
            if snapshot.pool_present && snapshot.state.is_none() {
                return Err(Status::invalid_argument(
                    "present pool requires catalog and readiness state",
                ));
            }
            let state = snapshot
                .state
                .map(|state| decode_state(state, hello).map(Arc::new))
                .transpose()
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            if !snapshot.pool_present && state.is_some() {
                return Err(Status::invalid_argument("withdrawn pool has state"));
            }
            stream
                .replace_state_snapshot(snapshot.revision, state)
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
        }
        Some(Event::Upsert(update)) => {
            let state = update.state.ok_or_else(|| {
                Status::invalid_argument("upsert requires catalog and readiness state")
            })?;
            let state = decode_state(state, hello)
                .map(Arc::new)
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            stream
                .upsert_state(update.revision, state)
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
        }
        Some(Event::Remove(update)) => {
            stream
                .remove(update.revision)
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
        }
        _ => return Err(Status::invalid_argument("unexpected Relay frame")),
    }
    Ok(())
}

/// Serve trusted-network Relay streams alongside the HTTP frontend, counting
/// in `metrics` what their checks find.
pub async fn serve_relay_views(
    listener: TcpListener,
    catalog: Arc<RelayGatedPoolCatalog>,
    metrics: RelayViewMetrics,
    shutdown: CancellationToken,
) -> Result<(), tonic::transport::Error> {
    let service = PoolViewReceiverServer::new(ReceiverService {
        catalog,
        unlisted: UnlistedPools::default(),
        metrics,
        shutdown: shutdown.clone(),
    })
    .max_decoding_message_size(MAX_POOL_VIEW_FRAME_BYTES)
    .max_encoding_message_size(MAX_POOL_VIEW_FRAME_BYTES);
    Server::builder()
        .http2_keepalive_interval(Some(Duration::from_secs(10)))
        .http2_keepalive_timeout(Some(Duration::from_secs(5)))
        .add_service(service)
        .serve_with_incoming_shutdown(TcpListenerStream::new(listener), shutdown.cancelled())
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::RelayAddresses;
    use crate::{DiscoveredPools, Metrics, PoolSnapshot};
    use dynamo_global_router::Pool;
    use std::net::SocketAddr;
    use tokio::sync::watch;

    #[tokio::test]
    async fn a_relay_streaming_for_an_unlisted_pool_is_logged_once_until_listed() {
        let key = PoolKey::new("east", "dynamo", "mocker").unwrap();
        let pool = V1PoolIdDeriver.derive(&key);
        let (discovery, candidates) = watch::channel(Arc::new(PoolSnapshot::default()));
        let cancel = CancellationToken::new();
        let catalog = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        let unlisted = UnlistedPools::default();
        assert!(unlisted.check(&catalog, &key, &pool));
        assert!(!unlisted.check(&catalog, &key, &pool));

        let frontends = vec!["http://east:8000".parse().unwrap()];
        let listed = Pool::new(&key, "qwen", "us-east-2", frontends);
        discovery.send_replace(Arc::new(PoolSnapshot::new(vec![listed])));
        assert!(!unlisted.check(&catalog, &key, &pool));
        // Unlisted again, it is logged again.
        discovery.send_replace(Arc::new(PoolSnapshot::default()));
        assert!(unlisted.check(&catalog, &key, &pool));
        cancel.cancel();
    }

    #[tokio::test]
    async fn a_relay_that_discovery_does_not_list_for_its_pool_is_counted_and_logged_once() {
        let key = PoolKey::new("east", "dynamo", "mocker").unwrap();
        let pool = V1PoolIdDeriver.derive(&key);
        let listed = Pool::new(&key, "", "us-east-2", Vec::new());
        let (_discovery, candidates) = watch::channel(Arc::new(PoolSnapshot::new(vec![listed])));
        let addresses = vec!["10.42.0.5".parse().unwrap(), "fd00::5".parse().unwrap()];
        let (relays, listed_relays) =
            watch::channel(Arc::new(RelayAddresses::from([(pool.clone(), addresses)])));
        let cancel = CancellationToken::new();
        let discovered = DiscoveredPools {
            pools: candidates.clone(),
            relays: listed_relays,
        };
        let catalog = RelayGatedPoolCatalog::for_discovery(discovered, cancel.clone(), None);
        let metrics = Metrics::new(None, Arc::default());
        let relay_views = metrics.relay_views();
        // The counter as `/metrics` shows it.
        let mismatches = || {
            let text = metrics.render(&PoolSnapshot::default()).unwrap();
            text.lines()
                .find_map(|line| {
                    line.strip_prefix("dynamo_global_frontend_relay_address_mismatches_total ")
                })
                .map(str::to_owned)
        };
        // Whether checking a stream for the pool from `peer` logs it.
        let check = |catalog: &RelayGatedPoolCatalog, peer: &str, logged: &mut bool| {
            let relay = peer.parse::<SocketAddr>().unwrap().ip();
            check_relay(catalog, &relay_views, &key, &pool, relay, logged)
        };
        assert_eq!(mismatches().as_deref(), Some("0"));

        // A Relay in another cluster whose cluster ID names this pool's
        // cluster: every check counts it, and only the first logs it.
        let mut logged = false;
        assert!(check(&catalog, "10.44.0.9:40000", &mut logged));
        assert!(!check(&catalog, "10.44.0.9:40000", &mut logged));
        assert_eq!(mismatches().as_deref(), Some("2"));
        // The pool's Relay, over either family, and over IPv4 as a dual-stack
        // socket shows it.
        for peer in [
            "10.42.0.5:40000",
            "[fd00::5]:40000",
            "[::ffff:10.42.0.5]:40000",
        ] {
            assert!(!check(&catalog, peer, &mut false));
        }
        // Nothing to compare with: discovery lists no Relays for the pool, or
        // the pools come from elsewhere.
        relays.send_replace(Arc::default());
        assert!(!check(&catalog, "10.44.0.9:40000", &mut false));
        let configured = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        assert!(!check(&configured, "10.44.0.9:40000", &mut false));
        assert_eq!(mismatches().as_deref(), Some("2"));
        cancel.cancel();
    }

    #[tokio::test]
    async fn unlisted_pools_start_over_past_their_cap() {
        let (_discovery, candidates) = watch::channel(Arc::new(PoolSnapshot::default()));
        let cancel = CancellationToken::new();
        let catalog = RelayGatedPoolCatalog::new(candidates, cancel.clone());
        let unlisted = UnlistedPools::default();
        for dgd in 0..=MAX_UNLISTED {
            let key = PoolKey::new("east", "dynamo", format!("mocker-{dgd}")).unwrap();
            assert!(unlisted.check(&catalog, &key, &V1PoolIdDeriver.derive(&key)));
        }
        assert_eq!(unlisted.0.lock().len(), 1);
        cancel.cancel();
    }
}
