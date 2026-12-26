// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::net::IpAddr;

use futures::{Stream, StreamExt};
use k8s_openapi::api::core::v1::Pod;
use kube::{
    Api, Client,
    runtime::{WatchStreamExt, watcher, watcher::Event},
};

fn ready_address(pod: &Pod) -> Option<IpAddr> {
    let status = pod.status.as_ref()?;
    if pod.metadata.deletion_timestamp.is_some()
        || status.phase.as_deref() != Some("Running")
        || !status
            .conditions
            .as_ref()?
            .iter()
            .any(|c| c.type_ == "Ready" && c.status == "True")
    {
        return None;
    }
    status.pod_ip.as_ref()?.parse().ok()
}

/// One atomic membership change. A relist can replace several Pods at once.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PodChanges {
    pub removed: Vec<(String, IpAddr)>,
    pub added: Vec<(String, IpAddr)>,
}

#[derive(Default)]
struct ReadyPods {
    current: HashMap<String, IpAddr>,
    pending: HashMap<String, IpAddr>,
    initialized: bool,
}

impl ReadyPods {
    fn update(&mut self, event: Event<Pod>) -> Option<PodChanges> {
        let mut changes = PodChanges::default();
        match event {
            Event::Init => {
                self.pending.clear();
                return None;
            }
            Event::InitApply(pod) => {
                if let Some(ip) = ready_address(&pod) {
                    self.pending.insert(pod.metadata.uid?, ip);
                }
                return None;
            }
            Event::InitDone => {
                let next = std::mem::take(&mut self.pending);
                for (uid, ip) in &next {
                    if self.current.get(uid) != Some(ip) {
                        changes.added.push((uid.clone(), *ip));
                    }
                }
                for (uid, ip) in std::mem::replace(&mut self.current, next) {
                    if self.current.get(&uid) != Some(&ip) {
                        changes.removed.push((uid, ip));
                    }
                }
                // Publish the first list even if the pool starts empty.
                if !self.initialized {
                    self.initialized = true;
                    return Some(changes);
                }
            }
            Event::Apply(pod) => {
                let ip = ready_address(&pod);
                let uid = pod.metadata.uid?;
                if self.current.get(&uid).copied() == ip {
                    return None;
                }
                if let Some(old) = self.current.remove_entry(&uid) {
                    changes.removed.push(old);
                }
                if let Some(ip) = ip {
                    self.current.insert(uid.clone(), ip);
                    changes.added.push((uid, ip));
                }
            }
            Event::Delete(pod) => {
                changes
                    .removed
                    .push(self.current.remove_entry(&pod.metadata.uid?)?);
            }
        }
        (!changes.removed.is_empty() || !changes.added.is_empty()).then_some(changes)
    }
}

/// Watch ready Pod UIDs and IPs in the client's namespace without Dynamo worker metadata.
pub async fn watch_ready_pods(
    selector: &str,
) -> anyhow::Result<impl Stream<Item = PodChanges> + use<>> {
    anyhow::ensure!(!selector.trim().is_empty(), "empty Pod selector");
    let pods = Api::<Pod>::default_namespaced(Client::try_default().await?);
    let config = watcher::Config::default().labels(selector);
    let events = watcher(pods, config).default_backoff();
    Ok(async_stream::stream! {
        let mut ready = ReadyPods::default();
        tokio::pin!(events);
        while let Some(event) = events.next().await {
            match event {
                Ok(event) => if let Some(changes) = ready.update(event) {
                    yield changes;
                },
                Err(error) => tracing::warn!(%error, "Pod watch failed, retrying"),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pod(uid: &str, ip: &str) -> Pod {
        serde_json::from_value(json!({
            "metadata": {"uid": uid},
            "status": {"phase": "Running", "podIP": ip,
                       "conditions": [{"type": "Ready", "status": "True"}]}
        }))
        .unwrap()
    }

    #[test]
    fn only_projected_changes_reach_the_consumer() {
        let mut pool = ReadyPods::default();
        let mut engine = pod("a", "10.0.0.1");
        let first = ("a".to_string(), "10.0.0.1".parse().unwrap());
        let second = ("a".to_string(), "10.0.0.2".parse().unwrap());
        assert_eq!(
            pool.update(Event::Apply(engine.clone())).unwrap().added,
            std::slice::from_ref(&first)
        );
        for i in 0..100 {
            engine.metadata.annotations = Some([("revision".to_string(), i.to_string())].into());
            engine.status.as_mut().unwrap().message = Some(i.to_string());
            assert_eq!(pool.update(Event::Apply(engine.clone())), None);
        }
        engine.status.as_mut().unwrap().pod_ip = Some("10.0.0.2".into());
        assert_eq!(
            pool.update(Event::Apply(engine.clone())),
            Some(PodChanges {
                removed: vec![first],
                added: vec![second.clone()],
            })
        );
        engine.status.as_mut().unwrap().conditions = None;
        assert_eq!(
            pool.update(Event::Apply(engine.clone())).unwrap().removed,
            [second]
        );
        assert_eq!(pool.update(Event::Delete(engine)), None);
    }

    #[test]
    fn relist_commits_once_and_discards_partial_lists() {
        let mut pool = ReadyPods::default();
        assert_eq!(pool.update(Event::Init), None);
        assert_eq!(pool.update(Event::InitDone), Some(PodChanges::default()));
        let a = pod("a", "10.0.0.1");
        let b = pod("b", "10.0.0.1");
        let original = pool.update(Event::Apply(a.clone())).unwrap().added;
        assert_eq!(pool.update(Event::Init), None);
        assert_eq!(pool.update(Event::InitApply(b.clone())), None);
        assert!(pool.current.contains_key("a"));
        assert_eq!(pool.update(Event::Init), None);
        assert_eq!(pool.update(Event::InitApply(a)), None);
        assert_eq!(pool.update(Event::InitDone), None);
        assert_eq!(pool.update(Event::Init), None);
        assert_eq!(pool.update(Event::InitApply(b.clone())), None);
        assert!(pool.current.contains_key("a"));
        let replacement = pool.update(Event::InitDone).unwrap();
        assert_eq!(replacement.removed, original);
        assert_eq!(
            replacement.added,
            [("b".to_string(), "10.0.0.1".parse().unwrap())]
        );
        assert_eq!(
            pool.update(Event::Delete(b)).unwrap().removed,
            replacement.added
        );
    }

    #[test]
    fn only_ready_running_pods_without_a_deletion_timestamp_are_published() {
        let mut pod = json!({
            "metadata": {"uid": "engine-1"},
            "status": {"phase": "Running", "podIP": "fd00::1",
                       "conditions": [{"type": "Ready", "status": "True"}]}
        });
        let address = |value| ready_address(&serde_json::from_value(value).unwrap());
        assert_eq!(address(pod.clone()), Some("fd00::1".parse().unwrap()));
        for (field, value) in [
            ("phase", json!("Failed")),
            ("conditions", json!([{"type":"Ready","status":"False"}])),
            ("podIP", json!(null)),
        ] {
            let mut changed = pod.clone();
            changed["status"][field] = value;
            assert_eq!(address(changed), None);
        }
        pod["metadata"]["deletionTimestamp"] = json!("2026-01-01T00:00:00Z");
        assert_eq!(address(pod), None);
    }
}
