// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::IpAddr;

use futures::{Stream, StreamExt};
use k8s_openapi::api::core::v1::Pod;
use kube::{
    Api, Client,
    runtime::{WatchStreamExt, reflector, watcher, watcher::Event},
};

fn ready_address(pod: &Pod) -> Option<(String, IpAddr)> {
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
    Some((
        pod.metadata.uid.clone()?,
        status.pod_ip.as_ref()?.parse().ok()?,
    ))
}

/// Watch matching Pods in the client's namespace without Dynamo worker metadata.
/// Publish complete (Pod UID, IP) snapshots, including an empty initial list.
pub async fn watch_ready_pods(
    selector: &str,
) -> anyhow::Result<impl Stream<Item = Vec<(String, IpAddr)>> + use<>> {
    anyhow::ensure!(!selector.trim().is_empty(), "empty Pod selector");
    let pods = Api::<Pod>::default_namespaced(Client::try_default().await?);
    let (store, writer) = reflector::store();
    let config = watcher::Config::default().labels(selector);
    let events = reflector(writer, watcher(pods, config)).default_backoff();
    Ok(async_stream::stream! {
        tokio::pin!(events);
        while let Some(event) = events.next().await {
            match event {
                // Keep the last complete set until a relist commits.
                Ok(Event::Init | Event::InitApply(_)) => continue,
                Ok(_) => yield store.state().iter().filter_map(|p| ready_address(p)).collect(),
                Err(error) => tracing::warn!(%error, "Pod watch failed, retrying"),
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_ready_running_pods_without_a_deletion_timestamp_are_published() {
        let mut pod = json!({
            "metadata": {"uid": "engine-1"},
            "status": {"phase": "Running", "podIP": "fd00::1",
                       "conditions": [{"type": "Ready", "status": "True"}]}
        });
        let address = |value| ready_address(&serde_json::from_value(value).unwrap());
        assert_eq!(
            address(pod.clone()),
            Some(("engine-1".into(), "fd00::1".parse().unwrap()))
        );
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
