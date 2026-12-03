// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Round trips from this process to each region, measured as the time to
//! open a TCP connection to a pool's first frontend, trying its resolved
//! addresses with staggered TCP connections.

use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use dynamo_global_common::PoolId;
use dynamo_global_router::{Pool, PoolSignals};
use futures::stream::{FuturesUnordered, StreamExt};
use tokio::net::{TcpStream, ToSocketAddrs, lookup_host};
use tokio::sync::watch;
use tokio::time::{Instant, MissedTickBehavior, timeout, timeout_at};
use tokio_util::sync::CancellationToken;

use crate::PoolSnapshot;

const SAMPLES: usize = 3;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Measures every pool in `pools` each `interval` until `cancel` fires, and
/// records each region's median in `signals`. A pool keeps its last round
/// trip when a later measurement fails.
pub async fn measure_round_trips(
    pools: watch::Receiver<Arc<PoolSnapshot>>,
    signals: Arc<PoolSignals>,
    interval: Duration,
    cancel: CancellationToken,
) {
    let mut last = HashMap::<PoolId, Duration>::new();
    let mut ticks = tokio::time::interval(interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = ticks.tick() => {}
        }
        let snapshot = pools.borrow().clone();
        let measurements = snapshot.pools().iter().filter_map(|pool| {
            let frontend = pool.frontends.first()?;
            let address = format!(
                "{}:{}",
                frontend.host_str()?,
                frontend.port_or_known_default()?
            );
            let pool = pool.id.clone();
            Some(async move { (pool, connect_time(&address).await) })
        });
        for (pool, round_trip) in futures::future::join_all(measurements).await {
            if let Some(round_trip) = round_trip {
                last.insert(pool, round_trip);
            } else {
                tracing::debug!(%pool, "Pool RTT probe produced no sample");
            }
        }
        last.retain(|pool, _| snapshot.pools().iter().any(|known| known.id == *pool));
        signals.set_region_round_trips(region_medians(snapshot.pools(), &last));
    }
}

/// The median round trip to each region's pools, over the pools measured.
fn region_medians(
    pools: &[Pool],
    round_trips: &HashMap<PoolId, Duration>,
) -> HashMap<String, Duration> {
    let mut by_region = HashMap::<&str, Vec<Duration>>::new();
    for pool in pools {
        if let Some(round_trip) = round_trips.get(&pool.id) {
            let region = pool.location.region.as_str();
            by_region.entry(region).or_default().push(*round_trip);
        }
    }
    by_region
        .into_iter()
        .map(|(region, mut round_trips)| {
            round_trips.sort();
            (region.to_owned(), round_trips[round_trips.len() / 2])
        })
        .collect()
}

/// Resolve once per measurement round. Samples prefer the last address that
/// connected in this round. The median excludes DNS and failed attempts.
async fn connect_time(address: impl ToSocketAddrs) -> Option<Duration> {
    let mut addresses: Vec<_> = timeout(CONNECT_TIMEOUT, lookup_host(address))
        .await
        .ok()?
        .ok()?
        .collect();
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        if let Some(elapsed) = connect_sample(&mut addresses, TcpStream::connect).await {
            samples.push(elapsed);
        }
    }
    samples.sort();
    samples.get(samples.len() / 2).copied()
}

/// Stagger connections within one sample deadline. Starting the next address
/// leaves earlier handshakes in flight so any of them can still win.
async fn connect_sample<T>(
    addresses: &mut [SocketAddr],
    connect: impl AsyncFn(SocketAddr) -> io::Result<T>,
) -> Option<Duration> {
    let deadline = Instant::now() + CONNECT_TIMEOUT;
    let mut pending = FuturesUnordered::new();
    let attempt = async |index: usize, address| {
        let start = Instant::now();
        connect(address)
            .await
            .ok()
            .map(|_| (index, start.elapsed()))
    };
    for (index, &address) in addresses.iter().enumerate() {
        let now = Instant::now();
        let remaining = deadline.saturating_duration_since(now);
        if remaining.is_zero() {
            break;
        }
        pending.push(attempt(index, address));
        let candidates = u32::try_from(addresses.len() - index).unwrap_or(u32::MAX);
        let next_start = now + remaining / candidates;
        while let Ok(Some(result)) = timeout_at(next_start, pending.next()).await {
            if let Some((winner, elapsed)) = result {
                if winner > 0 {
                    tracing::debug!(address = %addresses[winner], "Pool RTT probe used a fallback address");
                    addresses[..=winner].rotate_right(1);
                }
                return Some(elapsed);
            }
            // A refusal starts the next address immediately. After the last
            // launch, wait for the other pending handshakes until the deadline.
            if candidates > 1 {
                break;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::tests::pool;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn probes_the_next_address_when_the_first_refuses_connections() {
        // Port zero cannot name a listening TCP service.
        let unavailable = "127.0.0.1:0".parse().unwrap();
        let live = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addresses = [unavailable, live.local_addr().unwrap()];
        assert!(connect_time(&addresses[..]).await.is_some());
    }

    #[tokio::test]
    async fn probes_a_single_address_and_returns_none_without_a_connection() {
        let live = TcpListener::bind("127.0.0.1:0").await.unwrap();
        assert!(connect_time(live.local_addr().unwrap()).await.is_some());

        assert_eq!(connect_time("127.0.0.1:0").await, None);
        assert_eq!(connect_time(&[] as &[SocketAddr]).await, None);
    }

    #[tokio::test(start_paused = true)]
    async fn fallback_times_only_the_successful_handshake_and_reuses_its_address() {
        let slow = SocketAddr::from(([127, 0, 0, 1], 1));
        let live = SocketAddr::from(([127, 0, 0, 1], 2));
        let mut addresses = [slow, live];
        let handshake = Duration::from_millis(20);
        let connect = async |address| {
            if address == slow {
                std::future::pending::<()>().await;
            }
            tokio::time::sleep(handshake).await;
            Ok(())
        };

        let start = Instant::now();
        let rtt = connect_sample(&mut addresses, connect).await.unwrap();
        assert!(start.elapsed() >= CONNECT_TIMEOUT / 2 + handshake);
        assert_eq!(rtt, handshake);
        assert_eq!(addresses, [live, slow]);

        let start = Instant::now();
        assert_eq!(
            connect_sample(&mut addresses, connect).await,
            Some(handshake)
        );
        assert_eq!(start.elapsed(), handshake);

        // A formerly preferred address can fail between samples.
        let recovered = connect_sample(&mut addresses, async |address| {
            if address == live {
                return Err(io::ErrorKind::ConnectionRefused.into());
            }
            Ok(())
        })
        .await;
        assert!(recovered.is_some());
        assert_eq!(addresses, [slow, live]);
    }

    #[tokio::test(start_paused = true)]
    async fn slow_first_address_can_finish_after_the_fallback_refuses() {
        let first = SocketAddr::from(([127, 0, 0, 1], 1));
        let second = SocketAddr::from(([127, 0, 0, 1], 2));
        let mut addresses = [first, second];
        let handshake = Duration::from_secs(2);
        let start = Instant::now();
        let fallback_started = std::cell::Cell::new(None);
        let rtt = connect_sample(&mut addresses, async |address| {
            if address == first {
                tokio::time::sleep(handshake).await;
                Ok(())
            } else {
                fallback_started.set(Some(start.elapsed()));
                Err(io::ErrorKind::ConnectionRefused.into())
            }
        })
        .await;

        assert!(fallback_started.get().is_some_and(|t| t < handshake));
        assert_eq!(rtt, Some(handshake));
        assert_eq!(start.elapsed(), handshake);
        assert_eq!(addresses, [first, second]);
    }

    #[tokio::test(start_paused = true)]
    async fn stalled_addresses_share_a_single_sample_deadline() {
        let mut addresses = [1, 2, 3].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
        let attempted = std::cell::RefCell::new(Vec::new());
        let expected = addresses;
        let sockets = tokio::sync::Semaphore::new(addresses.len());
        let start = Instant::now();
        let result = connect_sample(&mut addresses, async |address| {
            let _socket = sockets.try_acquire().unwrap();
            attempted.borrow_mut().push(address);
            std::future::pending::<io::Result<()>>().await
        })
        .await;
        assert_eq!(result, None);
        assert_eq!(attempted.into_inner(), expected);
        assert_eq!(start.elapsed(), CONNECT_TIMEOUT);
        assert_eq!(sockets.available_permits(), expected.len());
    }

    #[test]
    fn each_region_takes_the_median_of_its_measured_pools() {
        let mut pools = [
            pool("ohio-a", "qwen", &["http://ohio-a:8000"]),
            pool("ohio-b", "qwen", &["http://ohio-b:8000"]),
            pool("ohio-c", "qwen", &["http://ohio-c:8000"]),
            pool("tokyo-a", "qwen", &["http://tokyo-a:8000"]),
            pool("tokyo-b", "qwen", &["http://tokyo-b:8000"]),
        ];
        for pool in &mut pools[3..] {
            pool.location.region = "ap-northeast-1".to_owned();
        }
        let round_trips = HashMap::from([
            (pools[0].id.clone(), Duration::from_millis(3)),
            (pools[1].id.clone(), Duration::from_millis(1)),
            (pools[2].id.clone(), Duration::from_millis(2)),
            (pools[3].id.clone(), Duration::from_millis(140)),
        ]);
        let medians = region_medians(&pools, &round_trips);
        assert_eq!(medians["us-east-2"], Duration::from_millis(2));
        // Tokyo-b is not measured yet; Tokyo-a alone gives the region's.
        assert_eq!(medians["ap-northeast-1"], Duration::from_millis(140));
        assert_eq!(medians.len(), 2);
    }

    #[tokio::test]
    async fn failed_probes_keep_old_measurements_only_while_the_pool_is_listed() {
        use dynamo_global_router::InFlightTracker;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let blue = pool("blue", "m", &[&url]);
        let unavailable = pool("blue", "m", &["http://127.0.0.1:0"]);
        let mut marker = pool("green", "m", &[&url]);
        marker.location.region = "second".into();
        let (catalog, pools) = watch::channel(Arc::new(PoolSnapshot::new(vec![blue.clone()])));
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let stop = CancellationToken::new();
        let task = tokio::spawn(measure_round_trips(
            pools,
            signals.clone(),
            Duration::from_millis(25),
            stop.clone(),
        ));
        let wait_for = async |expected: &[&str]| {
            timeout(Duration::from_secs(5), async {
                loop {
                    let regions = signals.region_round_trips();
                    if regions.len() == expected.len()
                        && expected.iter().all(|r| regions.contains_key(*r))
                    {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("region measurements did not follow the catalog");
        };
        let publish = |pools| catalog.send_replace(Arc::new(PoolSnapshot::new(pools)));
        wait_for(&["us-east-2"]).await;

        // The marker confirms that a round with the unavailable frontend finished.
        publish(vec![unavailable.clone(), marker.clone()]);
        wait_for(&["us-east-2", "second"]).await;
        publish(vec![]);
        wait_for(&[]).await;
        publish(vec![unavailable, marker.clone()]);
        wait_for(&["second"]).await;
        publish(vec![blue, marker]);
        wait_for(&["us-east-2", "second"]).await;

        stop.cancel();
        timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
    }
}
