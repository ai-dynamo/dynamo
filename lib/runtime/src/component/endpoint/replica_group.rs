// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lease-backed discovery for a service with warm standby replicas.
//! Only discovery changes on promotion/demotion. In-flight work keeps its handler.

use std::{collections::HashSet, num::NonZeroU32, time::Duration};

use anyhow::{Context, Result, ensure};
use etcd_client::{Compare, CompareOp, GetOptions, PutOptions, Txn, TxnOp, TxnOpResponse};
use tokio::time::{sleep, timeout};

use super::EndpointConfigBuilder;
use crate::component::Instance;
use crate::{
    config::HealthStatus,
    discovery::{DiscoveryInstance, INSTANCES_BUCKET},
    system_health::ReadinessHold,
    traits::DistributedRuntimeProvider,
    transports::etcd,
};

impl EndpointConfigBuilder {
    /// Bind a single component's endpoints locally, then publish them as one replica.
    /// The first endpoint identifies the budget. Requires etcd discovery. Use one
    /// group per runtime, with the same endpoint order and default on every replica.
    pub async fn serve_replica_group(builders: Vec<Self>, default: NonZeroU32) -> Result<()> {
        let first = builders
            .first()
            .and_then(|b| b.endpoint.as_ref())
            .context("a replica group needs at least one endpoint")?;
        let drt = first.drt().clone();
        let client = drt
            .discovery_etcd
            .clone()
            .context("replica budgets require etcd discovery")?;
        ensure!(
            client.lease_id() != 0,
            "replica budgets require a discovery lease"
        );
        let id = first.id();
        let mut names = HashSet::new();
        for builder in &builders {
            let ep = builder.endpoint.as_ref().context("missing endpoint")?;
            let other = ep.id();
            ensure!(
                other.namespace == id.namespace
                    && other.component == id.component
                    && ep.drt().connection_id() == drt.connection_id()
                    && !other.name.is_empty()
                    && !other.name.contains('/')
                    && names.insert(other.name),
                "replica group requires distinct endpoints on one component and runtime"
            );
        }

        let stop = drt.child_token();
        let _cancel_on_drop = stop.clone().drop_guard();
        let guard = drt.register_graceful_task();
        // The task owns cleanup even if a Python caller cancels its await.
        tokio::spawn(async move {
            let _guard = guard;
            let health = drt.system_health();
            let mut hold = Some(ReadinessHold::take(health.clone(), &id.name));
            let mut endpoints = Vec::new();
            let result = async {
                for builder in builders {
                    endpoints.push(builder.start_inner(false).await?);
                }
                let instances = endpoints
                    .iter()
                    .map(|ep| ep.instance().clone())
                    .collect::<Vec<_>>();
                let mut group = ReplicaGroup::new(&instances, &client, default)?;
                let mut retrying = false;
                while !stop.is_cancelled() {
                    match timeout(Duration::from_secs(5), group.reconcile()).await {
                        Ok(Ok(Some(active))) => {
                            let role = if active { "active" } else { "standby" };
                            let mut state = health.lock();
                            if state.replica_role != Some(role) {
                                tracing::info!(role, "Replica discovery role changed");
                                state.replica_role = Some(role);
                            }
                            if hold.is_some() && !stop.is_cancelled() {
                                state.set_health_status(HealthStatus::Ready);
                                drop(state);
                                drop(hold.take());
                                health.lock().set_endpoint_registered(&id.name);
                            }
                            retrying = false;
                        }
                        // Another replica won the transaction. Read the new membership.
                        Ok(Ok(None)) => {
                            sleep(Duration::from_millis(fastrand::u64(10..60))).await;
                            continue;
                        }
                        error => {
                            if !retrying {
                                tracing::warn!(?error, "Cannot refresh replica budget, retrying");
                            }
                            retrying = true;
                        }
                    }
                    tokio::select! {
                        _ = stop.cancelled() => break,
                        _ = sleep(Duration::from_millis(900 + fastrand::u64(0..200))) => {}
                    }
                }
                timeout(Duration::from_secs(5), group.withdraw()).await??;
                anyhow::Ok(())
            }
            .await;
            {
                let mut state = health.lock();
                state.replica_role = None;
                state.set_health_status(HealthStatus::NotReady);
                state.set_endpoint_health_status(&id.name, HealthStatus::NotReady);
            }
            for endpoint in endpoints {
                if let Err(error) = endpoint.shutdown().await {
                    tracing::warn!(%error, "Failed to stop replica endpoint");
                }
            }
            result
        })
        .await?
    }
}

struct ReplicaGroup<'a> {
    client: &'a etcd::Client,
    default: NonZeroU32,
    budget_key: String,
    prefix: String,
    records: Vec<(String, Vec<u8>)>,
    invalid_revision: Option<i64>,
}

impl<'a> ReplicaGroup<'a> {
    fn new(instances: &[Instance], client: &'a etcd::Client, default: NonZeroU32) -> Result<Self> {
        let first = &instances[0];
        let path = format!("{}/{}/{}", first.namespace, first.component, first.endpoint);
        let records = instances
            .iter()
            .map(|instance| {
                let key = format!(
                    "{INSTANCES_BUCKET}/{}",
                    instance.endpoint_instance_id().to_path()
                );
                let value = serde_json::to_vec(&DiscoveryInstance::Endpoint(instance.clone()))?;
                Ok((key, value))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            client,
            default,
            budget_key: format!("v1/replica_budgets/{path}"),
            prefix: format!("{INSTANCES_BUCKET}/{path}/"),
            records,
            invalid_revision: None,
        })
    }

    fn changes(&self, active: bool) -> Vec<TxnOp> {
        self.records
            .iter()
            .map(|(key, value)| {
                if active {
                    let options = PutOptions::new().with_lease(self.client.lease_id() as i64);
                    TxnOp::put(key.as_str(), value.clone(), Some(options))
                } else {
                    TxnOp::delete(key.as_str(), None)
                }
            })
            .collect()
    }

    async fn withdraw(&self) -> Result<()> {
        self.client
            .etcd_client()
            .txn(Txn::new().and_then(self.changes(false)))
            .await?;
        Ok(())
    }

    // A read-only transaction gives the override and membership at the same revision.
    // Only the primary endpoint is counted. Its creation revision defines seniority.
    async fn reconcile(&mut self) -> Result<Option<bool>> {
        let mut client = self.client.etcd_client();
        let read = Txn::new().and_then(vec![
            TxnOp::get(self.budget_key.as_str(), None),
            TxnOp::get(
                self.prefix.as_str(),
                Some(GetOptions::new().with_prefix().with_keys_only()),
            ),
        ]);
        let snapshot = client.txn(read).await?;
        let revision = snapshot
            .header()
            .context("missing etcd transaction header")?
            .revision();
        let responses = snapshot.op_responses();
        let [TxnOpResponse::Get(config), TxnOpResponse::Get(members)] = responses.as_slice() else {
            anyhow::bail!("unexpected replica budget transaction response");
        };
        let config = config.kvs().first();
        let rows = members.kvs();
        let config_revision = config.map_or(0, |kv| kv.mod_revision());
        let budget = match parse_budget(config.map(|kv| kv.value()), self.default) {
            Ok(limit) => limit,
            Err(error) => {
                // Preserve live registrations. If the last one disappears, one
                // replacement is safe under every valid positive budget.
                if self.invalid_revision != Some(config_revision) {
                    tracing::warn!(%error, "Invalid replica budget, preserving membership");
                    self.invalid_revision = Some(config_revision);
                }
                rows.len().max(1)
            }
        };
        let ours = rows
            .iter()
            .find(|kv| kv.key() == self.records[0].0.as_bytes());
        let active = match ours {
            Some(me) => {
                rows.iter()
                    .filter(|kv| {
                        (kv.create_revision(), kv.key()) < (me.create_revision(), me.key())
                    })
                    .count()
                    < budget
            }
            None => rows.len() < budget,
        };
        if active == ours.is_some() {
            return Ok(Some(active));
        }

        // Reject a changed budget or ANY insert since the snapshot, including
        // a new key we couldn't have named. Concurrent deletes only free slots.
        let write = Txn::new()
            .when(vec![
                Compare::mod_revision(self.budget_key.as_str(), CompareOp::Equal, config_revision),
                Compare::mod_revision(self.prefix.as_str(), CompareOp::Less, revision + 1)
                    .with_prefix(),
            ])
            .and_then(self.changes(active));
        Ok(client.txn(write).await?.succeeded().then_some(active))
    }
}

fn parse_budget(value: Option<&[u8]>, default: NonZeroU32) -> Result<usize> {
    let limit = match value {
        None => default,
        Some(bytes) => std::str::from_utf8(bytes)?
            .trim()
            .parse::<NonZeroU32>()
            .context("replica budget must be a positive integer")?,
    };
    Ok(limit.get() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_missing_override_uses_the_default() {
        let default = NonZeroU32::new(2).unwrap();
        assert_eq!(parse_budget(None, default).unwrap(), 2);
        assert_eq!(parse_budget(Some(b"3\n"), default).unwrap(), 3);
        for value in [b"0".as_slice(), b"", b"-1", b"4294967296", b"\xff", b"1.5"] {
            assert!(parse_budget(Some(value), default).is_err());
        }
    }

    #[cfg(any(feature = "testing-etcd", feature = "integration"))]
    #[test]
    fn concurrent_replicas_share_one_budget_and_follow_live_overrides() {
        use crate::{Runtime, component::TransportType};
        use futures::future::join_all;

        let runtime = Runtime::single_threaded().unwrap();
        runtime.primary().block_on(async {
            timeout(Duration::from_secs(20), async {
                let namespace = format!("budget-{}", uuid::Uuid::new_v4().simple());
                let mut clients = Vec::new();
                for _ in 0..4 {
                    clients.push(
                        etcd::Client::new(etcd::ClientOptions::default(), runtime.clone())
                            .await
                            .unwrap(),
                    );
                }
                let mut groups = clients
                    .iter()
                    .map(|client| {
                        let instances =
                            ["generate", "best_worker_id", "get_overlap_scores"].map(|name| {
                                Instance {
                                    namespace: namespace.clone(),
                                    component: "router".into(),
                                    endpoint: name.into(),
                                    instance_id: client.lease_id(),
                                    transport: TransportType::Tcp("127.0.0.1:12345".into()),
                                    device_type: None,
                                    request_plane_codec: None,
                                }
                            });
                        ReplicaGroup::new(&instances, client, NonZeroU32::new(2).unwrap()).unwrap()
                    })
                    .collect::<Vec<_>>();

                let mut admin = clients[0].etcd_client();
                let budget_key = groups[0].budget_key.clone();
                let key = budget_key.as_str();
                let mut oldest = None;
                for (setting, expected) in [(None, 2), (Some("3"), 3), (Some("1"), 1), (None, 2)] {
                    if let Some(value) = setting {
                        admin.put(key, value, None).await.unwrap();
                    } else {
                        admin.delete(key, None).await.unwrap();
                    }
                    // Start every contender together. A conflict returns None and must retry.
                    for _ in 0..4 {
                        let results =
                            join_all(groups.iter_mut().map(ReplicaGroup::reconcile)).await;
                        let roles = results.into_iter().collect::<Result<Vec<_>>>().unwrap();
                        let rows = clients[0].kv_get_prefix(&groups[0].prefix).await.unwrap();
                        assert!(rows.len() <= expected);
                        if roles.iter().all(Option::is_some) {
                            break;
                        }
                    }
                    let rows = clients[0]
                        .kv_get_prefix(&format!("{INSTANCES_BUCKET}/{namespace}/router/"))
                        .await
                        .unwrap();
                    assert_eq!(rows.len(), 3 * expected);
                    let first = rows
                        .iter()
                        .min_by_key(|row| row.create_revision())
                        .unwrap()
                        .lease();
                    assert_eq!(*oldest.get_or_insert(first), first);
                    for group in &groups {
                        let count = rows
                            .iter()
                            .filter(|row| row.lease() == group.client.lease_id() as i64)
                            .count();
                        assert!(count == 0 || count == 3);
                    }
                }
                for group in &groups {
                    group.withdraw().await.unwrap();
                }
                admin.put(key, "0", None).await.unwrap();
                for group in &mut groups {
                    group.reconcile().await.unwrap();
                }
                assert_eq!(
                    clients[0]
                        .kv_get_prefix(&groups[0].prefix)
                        .await
                        .unwrap()
                        .len(),
                    1
                );
                admin.delete(key, None).await.unwrap();
                for group in &groups {
                    group.withdraw().await.unwrap();
                }
            })
            .await
            .expect("replica budget integration test timed out");
            runtime.shutdown();
        });
    }
}
