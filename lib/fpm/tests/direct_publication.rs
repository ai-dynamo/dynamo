// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{BufRead, BufReader};
use std::time::Duration;

use anyhow::{Context, Result};
use dynamo_fpm::FpmDirectPublisher;
use dynamo_mocker::common::protocols::ForwardPassSnapshot;
use dynamo_runtime::component::{Instance, TransportType};
use dynamo_runtime::config::environment_names::{event_plane, llm, zmq_broker};
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::pipeline::network::ResponsePlaneMode;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_runtime::{DistributedRuntime, Runtime};
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use tokio::time::timeout;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn filtered_pass_reaches_full_trace_and_canary() -> Result<()> {
    // The trace policy caches the output prefix once per process. Each runtime has its own producer ID.
    const OUTPUT: &str = concat!(env!("CARGO_TARGET_TMPDIR"), "/direct-publication");
    temp_env::async_with_vars(
        [
            (llm::fpm_trace::DYN_FPM_OUTPUT_PATH, Some(OUTPUT)),
            (llm::fpm_trace::DYN_FPM_TRACE, Some("1")),
            (llm::fpm_trace::DYN_FPM_MODE, Some("full")),
            (llm::fpm_trace::DYN_FPM_JSONL_GZ_ROLL_BYTES, None),
            (llm::fpm_trace::DYN_FPM_MAX_SEGMENTS, None),
            (llm::fpm_trace::DYN_FPM_SAMPLE_INTERVAL_MS, None),
            (llm::DYN_FPM_PUBLISH_MODE, Some("full")),
            ("DYN_HEALTH_CHECK_ENABLED", Some("true")),
            (event_plane::DYN_EVENT_PLANE_HOST, Some("127.0.0.1")),
            (zmq_broker::DYN_ZMQ_BROKER_ENABLED, None),
            (zmq_broker::DYN_ZMQ_BROKER_URL, None),
        ],
        timeout(Duration::from_secs(10), async {
            let drt = DistributedRuntime::new(
                Runtime::from_current()?,
                DistributedConfig {
                    response_plane: Some(ResponsePlaneMode::Tcp),
                    ..DistributedConfig::process_local()
                },
            )
            .await?;
            let trace_path = tempfile::TempPath::try_from_path(format!(
                "{OUTPUT}.{}.000000.jsonl.gz",
                drt.connection_id()
            ))?;
            let endpoint = drt
                .namespace("test")?
                .component("worker")?
                .endpoint("generate");
            let progress = {
                let health = drt.system_health();
                let health = health.lock();
                let instance = Instance {
                    namespace: "test".into(),
                    component: "worker".into(),
                    endpoint: endpoint.name().into(),
                    instance_id: drt.connection_id(),
                    transport: TransportType::Nats(endpoint.name().into()),
                    device_type: None,
                    request_plane_codec: None,
                };
                health.register_health_check_target(endpoint.name(), instance, Value::Null);
                health
                    .get_endpoint_progress_notifier(endpoint.name())
                    .unwrap()
            };
            let (publisher, ranks) = temp_env::async_with_vars(
                [
                    (llm::DYN_FPM_PUBLISH_MODE, Some("on_change")),
                    (llm::DYN_FPM_MIN_PUBLISH_INTERVAL_MS, Some("0")),
                    // Longer than the test timeout, so steady passes cannot trigger a refresh.
                    (llm::DYN_FPM_MAX_PUBLISH_INTERVAL_MS, Some("60000")),
                ],
                FpmDirectPublisher::new(endpoint.clone(), "worker".into(), 1),
            )
            .await?;
            publisher.disable_idle_heartbeat();
            let rank = &ranks[0];
            let mut subscriber =
                EventSubscriber::for_endpoint(&endpoint, "forward-pass-metrics").await?;
            // Wait for the ZMQ subscription to reach the publisher.
            loop {
                rank.publish(ForwardPassSnapshot::default())?;
                if let Ok(Some(frame)) = timeout(Duration::from_millis(50), subscriber.next()).await
                {
                    frame?;
                    break;
                }
            }
            for _ in 0..2 {
                rank.publish(ForwardPassSnapshot {
                    wall_time_secs: 0.01,
                    num_decode_requests: 1,
                    ..Default::default()
                })?;
                progress.notified().await;
            }
            // A queued-work heartbeat marks the end of the ordered event stream.
            rank.publish(ForwardPassSnapshot {
                num_queued_prefill: 1,
                ..Default::default()
            })?;
            let mut published = Vec::new();
            loop {
                let event = subscriber.next().await.context("event stream closed")??;
                let frame: Value = rmp_serde::from_slice(&event.payload)?;
                if frame["queued_requests"]["num_prefill_requests"] == 1 {
                    break;
                }
                if frame["wall_time"].as_f64().unwrap() > 0.0 {
                    published.push(frame["counter_id"].as_u64().unwrap());
                }
            }
            // The trace writer holds a graceful shutdown guard until gzip is finalized.
            drt.shutdown();
            drt.primary_token().cancelled().await;
            let mut traced = Vec::new();
            let gzip = MultiGzDecoder::new(std::fs::File::open(&trace_path)?);
            for line in BufReader::new(gzip).lines() {
                let row: Value = serde_json::from_str(&line?)?;
                let frame = &row["event"]["fpm"];
                if frame["wall_time"].as_f64().unwrap() > 0.0 {
                    traced.push(frame["counter_id"].as_u64().unwrap());
                }
            }
            assert_eq!(traced.len(), 2);
            assert_eq!(traced[1], traced[0] + 1);
            assert_eq!(published, traced[..1]);
            Ok(())
        }),
    )
    .await
    .context("timed out waiting for the worker, canary, subscriber, or trace writer")?
}
