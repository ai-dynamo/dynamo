// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use anyhow::{Context, Result};
use dynamo_fpm::FpmDirectPublisher;
use dynamo_mocker::common::protocols::ForwardPassSnapshot;
use dynamo_runtime::config::environment_names::{event_plane, llm, zmq_broker};
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use dynamo_runtime::{DistributedRuntime, Runtime};
use serde_json::Value;
use tokio::time::{Instant, timeout};

/// Longer than a heartbeat interval, so a heartbeat that is due shows up.
const QUIET: Duration = Duration::from_millis(1500);

async fn next_frame(subscriber: &mut EventSubscriber) -> Result<Value> {
    let event = subscriber.next().await.context("FPM stream closed")??;
    Ok(rmp_serde::from_slice(&event.payload)?)
}

async fn assert_silent(subscriber: &mut EventSubscriber) -> Result<()> {
    if let Ok(frame) = timeout(QUIET, next_frame(subscriber)).await {
        anyhow::bail!("unexpected frame: {}", frame?);
    }
    Ok(())
}

fn pass() -> ForwardPassSnapshot {
    ForwardPassSnapshot {
        wall_time_secs: 0.01,
        num_decode_requests: 1,
        ..Default::default()
    }
}

/// An engine that reports its idle state gets heartbeats for the ranks it
/// stopped stepping, and for no other rank however long their passes take.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeats_follow_the_idle_state_the_engine_reports() -> Result<()> {
    temp_env::async_with_vars(
        [
            (llm::DYN_FPM_PUBLISH_MODE, Some("full")),
            (llm::fpm_trace::DYN_FPM_TRACE, None),
            (event_plane::DYN_EVENT_PLANE_HOST, Some("127.0.0.1")),
            (zmq_broker::DYN_ZMQ_BROKER_ENABLED, None),
            (zmq_broker::DYN_ZMQ_BROKER_URL, None),
        ],
        timeout(Duration::from_secs(30), async {
            let drt = DistributedRuntime::new(
                Runtime::from_current()?,
                DistributedConfig::process_local(),
            )
            .await?;
            let endpoint = drt.namespace("test")?.component("worker")?.endpoint("idle");
            let (publisher, ranks) =
                FpmDirectPublisher::for_engine(endpoint.clone(), "worker".into(), 4, 2).await?;
            assert!(publisher.set_idle(3, None).is_err());
            assert!(publisher.set_idle(6, None).is_err());

            let mut subscriber =
                EventSubscriber::for_endpoint(&endpoint, "forward-pass-metrics").await?;
            // Wait for the ZMQ subscription to reach the publisher.
            loop {
                ranks[1].publish(pass())?;
                if let Ok(frame) =
                    timeout(Duration::from_millis(50), next_frame(&mut subscriber)).await
                {
                    assert_eq!(frame?["dp_rank"], 5);
                    break;
                }
            }
            // Rank 4 never reported anything and rank 5 is in a long pass, so
            // only the passes from above can still arrive.
            while let Ok(frame) = timeout(QUIET, next_frame(&mut subscriber)).await {
                assert!(frame?["wall_time"].as_f64() > Some(0.0));
            }

            // An idle rank repeats its waiting queue, and its peer stays silent.
            ranks[0].publish(pass())?;
            let published = Instant::now();
            publisher.set_idle(
                4,
                Some(ForwardPassSnapshot {
                    num_queued_prefill: 3,
                    ..Default::default()
                }),
            )?;
            assert!(next_frame(&mut subscriber).await?["wall_time"].as_f64() > Some(0.0));
            for _ in 0..2 {
                let frame = next_frame(&mut subscriber).await?;
                assert_eq!(frame["dp_rank"], 4);
                assert_eq!(frame["wall_time"], 0.0);
                assert_eq!(frame["queued_requests"]["num_prefill_requests"], 3);
                assert!(frame.get("iteration_id").is_none());
                // The last pass stays the newest frame for a full interval.
                assert!(published.elapsed() >= Duration::from_millis(900));
            }

            // Resuming ends the heartbeats before the first pass finishes. Some
            // can still be on their way; the test times out if they never stop.
            publisher.set_idle(4, None)?;
            while let Ok(frame) = timeout(QUIET, next_frame(&mut subscriber)).await {
                frame?;
            }

            // So does a pass, should the resume report be missing.
            publisher.set_idle(4, Some(ForwardPassSnapshot::default()))?;
            ranks[0].publish(pass())?;
            // A heartbeat that was due can come before the pass.
            while next_frame(&mut subscriber).await?["wall_time"] == 0.0 {}
            assert_silent(&mut subscriber).await?;
            drt.shutdown();
            Ok(())
        }),
    )
    .await
    .context("timed out")?
}
