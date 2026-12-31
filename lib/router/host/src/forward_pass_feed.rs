// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engines' forward passes for a request classifier, from the event-plane topic that
//! workers publish them on and that the planner reads too.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use dynamo_admission::{ForwardPass, KvLoad, PrefillProgress, RequestDetail};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::component::Endpoint;
use dynamo_runtime::traits::DistributedRuntimeProvider;
use dynamo_runtime::transports::event_plane::EventSubscriber;
use parking_lot::Mutex;
use serde::Deserialize;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

/// `FPM_TOPIC` in the `dynamo-fpm` crate, which the workers publish with.
const FORWARD_PASS_TOPIC: &str = "forward-pass-metrics";
/// The schema version this reader knows, `FPM_VERSION` in `forward_pass_metrics.py`.
const FORWARD_PASS_VERSION: i32 = 1;
/// Passes kept for a classifier that has not read them yet.
const BUFFERED_PASSES: usize = 4096;
/// The wait before a subscription that failed or ended is made again.
const RESUBSCRIBE_AFTER: Duration = Duration::from_secs(5);

/// The fields read from Python's `ForwardPassMetrics`.
#[derive(Deserialize)]
struct Report {
    version: i32,
    worker_id: String,
    dp_rank: u32,
    counter_id: u64,
    wall_time: f64,
    scheduled_requests: Scheduled,
    queued_requests: Queued,
    #[serde(default)]
    iteration_id: Option<u64>,
    #[serde(default)]
    request_detail: Option<Detail>,
}

#[derive(Deserialize)]
struct Detail {
    prefills: Vec<Prefill>,
    kv_loads: Vec<Load>,
    end_time: f64,
}

#[derive(Deserialize)]
struct Prefill {
    request_id: String,
    num_tokens: u64,
    num_computed_tokens: u64,
}

#[derive(Deserialize)]
struct Load {
    request_id: String,
    num_tokens: u64,
    start_time: f64,
    finish_time: Option<f64>,
}

impl From<Detail> for RequestDetail {
    fn from(detail: Detail) -> Self {
        let prefills = detail.prefills.into_iter().map(|prefill| PrefillProgress {
            request_id: prefill.request_id,
            tokens: prefill.num_tokens,
            computed_before: prefill.num_computed_tokens,
        });
        let kv_loads = detail.kv_loads.into_iter().map(|load| KvLoad {
            request_id: load.request_id,
            tokens: load.num_tokens,
            start_time: load.start_time,
            finish_time: load.finish_time,
        });
        Self {
            prefills: prefills.collect(),
            kv_loads: kv_loads.collect(),
            end_time: detail.end_time,
        }
    }
}

#[derive(Deserialize)]
struct Scheduled {
    num_prefill_requests: u32,
    sum_prefill_tokens: u64,
    sum_prefill_kv_tokens: u64,
    num_decode_requests: u32,
    sum_decode_kv_tokens: u64,
}

#[derive(Deserialize)]
struct Queued {
    num_prefill_requests: u32,
    sum_prefill_tokens: u64,
    num_decode_requests: u32,
    sum_decode_kv_tokens: u64,
}

impl Report {
    fn into_pass(self, received_at: tokio::time::Instant) -> anyhow::Result<ForwardPass> {
        anyhow::ensure!(
            self.version == FORWARD_PASS_VERSION,
            "schema version {} is not {FORWARD_PASS_VERSION}",
            self.version
        );
        let worker = WorkerWithDpRank::new(self.worker_id.parse()?, self.dp_rank);
        let mut pass = ForwardPass::new(
            worker,
            Duration::try_from_secs_f64(self.wall_time)?,
            received_at,
        );
        pass.scheduled_prefill_requests = self.scheduled_requests.num_prefill_requests;
        pass.scheduled_prefill_tokens = self.scheduled_requests.sum_prefill_tokens;
        pass.scheduled_prefill_kv_tokens = self.scheduled_requests.sum_prefill_kv_tokens;
        pass.scheduled_decode_requests = self.scheduled_requests.num_decode_requests;
        pass.scheduled_decode_kv_tokens = self.scheduled_requests.sum_decode_kv_tokens;
        pass.queued_prefill_requests = self.queued_requests.num_prefill_requests;
        pass.queued_prefill_tokens = self.queued_requests.sum_prefill_tokens;
        pass.queued_decode_requests = self.queued_requests.num_decode_requests;
        pass.queued_decode_kv_tokens = self.queued_requests.sum_decode_kv_tokens;
        pass.iteration_id = self.iteration_id;
        pass.request_detail = self.request_detail.map(RequestDetail::from);
        Ok(pass)
    }
}

/// The forward passes of one model's pools, for its classifier. Nothing is subscribed until
/// the classifier asks for the passes, so a classifier that does not costs nothing here.
#[derive(Clone, Default)]
pub(crate) struct ForwardPassFeed(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    /// Set by the first [`ForwardPassFeed::subscribe`].
    passes: Option<broadcast::Sender<Arc<ForwardPass>>>,
    /// Pools to subscribe to at that point.
    waiting: Vec<(Endpoint, CancellationToken)>,
}

impl ForwardPassFeed {
    /// Include the workers of `endpoint` until `cancel` fires.
    pub(crate) fn add_pool(&self, endpoint: Endpoint, cancel: CancellationToken) {
        let mut state = self.0.lock();
        match &state.passes {
            Some(passes) => spawn(endpoint, passes.clone(), cancel),
            None => {
                state.waiting.retain(|(_, cancel)| !cancel.is_cancelled());
                state.waiting.push((endpoint, cancel));
            }
        }
    }

    pub(crate) fn subscribe(&self) -> broadcast::Receiver<Arc<ForwardPass>> {
        let mut state = self.0.lock();
        if let Some(passes) = &state.passes {
            return passes.subscribe();
        }
        let (passes, receiver) = broadcast::channel(BUFFERED_PASSES);
        for (endpoint, cancel) in state.waiting.drain(..) {
            spawn(endpoint, passes.clone(), cancel);
        }
        state.passes = Some(passes);
        receiver
    }
}

fn spawn(
    endpoint: Endpoint,
    passes: broadcast::Sender<Arc<ForwardPass>>,
    cancel: CancellationToken,
) {
    let runtime = endpoint.drt().runtime().secondary();
    runtime.spawn(async move {
        let _ = cancel.run_until_cancelled(feed(endpoint, passes)).await;
    });
}

/// Finds the reports that are missing from the number each rank gives its reports.
#[derive(Default)]
struct Gaps {
    last: HashMap<WorkerWithDpRank, u64>,
    missed: u64,
}

impl Gaps {
    /// The reports missing between `counter_id` and the rank's last one, and whether to log it:
    /// at the first gap and each time the total doubles.
    fn record(&mut self, worker: WorkerWithDpRank, counter_id: u64) -> (u64, bool) {
        // A lower number is an engine that restarted.
        let missed = self
            .last
            .insert(worker, counter_id)
            .and_then(|last| counter_id.checked_sub(last)?.checked_sub(1))
            .unwrap_or(0);
        let before = self.missed;
        self.missed = before.saturating_add(missed);
        (missed, self.missed.checked_ilog2() > before.checked_ilog2())
    }
}

async fn feed(endpoint: Endpoint, passes: broadcast::Sender<Arc<ForwardPass>>) {
    let mut skipped = 0u64;
    let mut gaps = Gaps::default();
    loop {
        match EventSubscriber::for_endpoint(&endpoint, FORWARD_PASS_TOPIC).await {
            Ok(subscriber) => {
                let mut reports = subscriber.typed::<Report>();
                while let Some(report) = reports.next().await {
                    let pass = report.and_then(|(_, report)| {
                        let counter_id = report.counter_id;
                        let mut pass = report.into_pass(tokio::time::Instant::now())?;
                        let (missed, log) = gaps.record(pass.worker, counter_id);
                        pass.missed_reports = missed;
                        if log {
                            tracing::warn!(
                                endpoint = %endpoint.id(),
                                missed_reports = gaps.missed,
                                "The request classifier does not get every forward pass. Workers leave out passes with a steady load unless DYN_FPM_PUBLISH_MODE=full is set on them"
                            );
                        }
                        Ok(pass)
                    });
                    match pass {
                        // An error only says that no classifier listens now.
                        Ok(pass) => drop(passes.send(Arc::new(pass))),
                        Err(error) => {
                            skipped += 1;
                            if skipped.is_power_of_two() {
                                tracing::warn!(endpoint = %endpoint.id(), skipped, %error, "Skipped a forward-pass report");
                            }
                        }
                    }
                }
                tracing::warn!(endpoint = %endpoint.id(), "Forward-pass subscription ended; subscribing again");
            }
            Err(error) => {
                tracing::warn!(endpoint = %endpoint.id(), %error, "Could not subscribe to forward passes; trying again");
            }
        }
        tokio::time::sleep(RESUBSCRIBE_AFTER).await;
    }
}

#[cfg(test)]
mod tests {
    use dynamo_runtime::transports::event_plane::EventPublisher;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};

    use super::*;

    /// A report as workers encode it, with fields this reader does not use.
    fn report(worker_id: &str, version: i32) -> serde_json::Value {
        serde_json::json!({
            "version": version,
            "worker_id": worker_id,
            "dp_rank": 2,
            "counter_id": 7,
            "wall_time": 0.025,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 512,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 2048,
                "num_decode_requests": 30,
                "sum_decode_kv_tokens": 90_000,
                "var_decode_kv_tokens": 1.0,
            },
            "queued_requests": {
                "num_prefill_requests": 3,
                "sum_prefill_tokens": 4000,
                "var_prefill_length": 0.0,
                "num_decode_requests": 2,
                "sum_decode_kv_tokens": 6000,
                "var_decode_kv_tokens": 0.0,
            },
            "iteration_id": 41,
            "request_detail": {
                "prefills": [
                    {"request_id": "a", "num_tokens": 512, "num_computed_tokens": 2048},
                ],
                "kv_loads": [
                    {"request_id": "b", "num_tokens": 64, "start_time": 9.5, "finish_time": 10.0},
                    {"request_id": "c", "num_tokens": 32, "start_time": 10.0, "finish_time": null},
                ],
                "end_time": 10.25,
            },
        })
    }

    #[test]
    fn a_gap_in_a_ranks_report_numbers_is_counted_and_logged_as_it_doubles() {
        let rank = |rank| WorkerWithDpRank::new(1, rank);
        let mut gaps = Gaps::default();
        // The first report of a rank can have any number: the router may have started later.
        assert_eq!(gaps.record(rank(0), 40), (0, false));
        assert_eq!(gaps.record(rank(1), 7), (0, false));
        assert_eq!(gaps.record(rank(0), 41), (0, false));
        assert_eq!(gaps.record(rank(0), 43), (1, true));
        assert_eq!(gaps.record(rank(1), 10), (2, true));
        assert_eq!(gaps.record(rank(0), 44), (0, false));
        // The total goes from 3 to 4, then to 5.
        assert_eq!(gaps.record(rank(0), 46), (1, true));
        assert_eq!(gaps.record(rank(0), 48), (1, false));
        // An engine that restarted counts from the start; a repeated report is no gap.
        assert_eq!(gaps.record(rank(0), 1), (0, false));
        assert_eq!(gaps.record(rank(0), 1), (0, false));
        assert_eq!(gaps.record(rank(0), 3), (1, false));
    }

    /// Publishes until `passes` has one from `worker_id`: a subscription can start after the
    /// first reports.
    async fn pass_from(
        worker_id: u64,
        publisher: &EventPublisher,
        passes: &mut broadcast::Receiver<Arc<ForwardPass>>,
    ) -> Arc<ForwardPass> {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                // Neither of the first two is a pass this reader can use.
                for report in [
                    report("not-a-worker-id", 1),
                    report(&worker_id.to_string(), 2),
                    report(&worker_id.to_string(), 1),
                ] {
                    publisher.publish(&report).await.unwrap();
                }
                while let Ok(Ok(pass)) =
                    tokio::time::timeout(Duration::from_millis(50), passes.recv()).await
                {
                    if pass.worker.worker_id == worker_id {
                        return pass;
                    }
                }
            }
        })
        .await
        .expect("a published pass must reach the classifier")
    }

    #[tokio::test]
    #[serial_test::serial]
    async fn passes_of_every_pool_reach_a_classifier_that_asks_and_nothing_is_read_before() {
        let runtime = Runtime::from_current().unwrap();
        let distributed = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let component = distributed
            .namespace(format!("forward-passes-{}", uuid::Uuid::new_v4()))
            .unwrap()
            .component("workers")
            .unwrap();
        let (early, late) = (component.endpoint("early"), component.endpoint("late"));
        let cancel = CancellationToken::new();
        let feed = ForwardPassFeed::default();

        feed.add_pool(early.clone(), cancel.clone());
        assert!(feed.0.lock().passes.is_none());
        assert_eq!(feed.0.lock().waiting.len(), 1);

        let mut passes = feed.subscribe();
        assert!(feed.0.lock().waiting.is_empty());
        // A pool found after the classifier subscribed, as a replaced prefill pool is.
        feed.add_pool(late.clone(), cancel.clone());

        let publisher = EventPublisher::for_endpoint(&early, FORWARD_PASS_TOPIC)
            .await
            .unwrap();
        let pass = pass_from(1234, &publisher, &mut passes).await;
        let mut expected = ForwardPass::new(
            WorkerWithDpRank::new(1234, 2),
            Duration::from_millis(25),
            pass.received_at,
        );
        expected.scheduled_prefill_requests = 1;
        expected.scheduled_prefill_tokens = 512;
        expected.scheduled_prefill_kv_tokens = 2048;
        expected.scheduled_decode_requests = 30;
        expected.scheduled_decode_kv_tokens = 90_000;
        expected.queued_prefill_requests = 3;
        expected.queued_prefill_tokens = 4000;
        expected.queued_decode_requests = 2;
        expected.queued_decode_kv_tokens = 6000;
        expected.iteration_id = Some(41);
        let load = |request_id: &str, tokens, start_time, finish_time| KvLoad {
            request_id: request_id.to_owned(),
            tokens,
            start_time,
            finish_time,
        };
        expected.request_detail = Some(RequestDetail {
            prefills: vec![PrefillProgress {
                request_id: "a".to_owned(),
                tokens: 512,
                computed_before: 2048,
            }],
            kv_loads: vec![load("b", 64, 9.5, Some(10.0)), load("c", 32, 10.0, None)],
            end_time: 10.25,
        });
        assert_eq!(*pass, expected);
        assert_eq!(pass.active_requests(), 36);
        assert!(!pass.is_heartbeat());

        let publisher = EventPublisher::for_endpoint(&late, FORWARD_PASS_TOPIC)
            .await
            .unwrap();
        pass_from(5678, &publisher, &mut passes).await;

        cancel.cancel();
        distributed.shutdown();
    }
}
