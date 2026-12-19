// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live end-to-end POC: streams custom worker metrics over gRPC (`SubscribeMetrics`, mirroring
//! `SubscribeKvEvents`) from live `qwenjamin-franklin` (`qf`) workers into Dynamo's
//! `DataLayerWriter` via `MetricIngestManager` + `GrpcMetricSource`, and proves a custom Dynamo
//! routing policy reads them on BOTH the request path (`WorkerInputs::WORKER_METRICS` + lent
//! `&PoolSnapshot`) and the background path (`PoolStateHandle::changed().await`), shifting live
//! routing decisions immediately when a worker's metrics flip via gRPC `SetMetrics`.
//!
//! Use two dedicated QF workers with the `dynamo.metrics.v1.WorkerMetrics` service.
//! This demo changes their synthetic metrics. The optional HTTP addresses enable chat probes.
//!
//! ```sh
//! cargo run -p dynamo-scheduler --example qwenjamin_data_layer_poc -- \
//!   --worker 1=http://127.0.0.1:50151,127.0.0.1:18101 \
//!   --worker 2=http://127.0.0.1:50152,127.0.0.1:18102
//! ```

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use dynamo_admission::{PolicyProfile, RouterQueuePolicy};
use dynamo_kv_indexer::IndexerPolicy;
use dynamo_router_data_layer::grpc_ingest::{
    GetMetricsRequest, GrpcMetricSource, MetricEntry, SetMetricsRequest, WorkerMetricsClient,
};
use dynamo_router_data_layer::{MetricId, MetricIngestManager};
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_scheduler::{
    DEFAULT_MODEL_NAME, PromptRequest, RouterConfig, RoutingConstraints, SelectRequest,
    SelectionCacheConfig, SelectionCore, SelectionHost, TrackingHashConfig, TrackingHashContext,
    WorkerRequest, WorkerSelectionPolicyFactory, default_routing_group,
};
use dynamo_worker_selection::experimental::pool_state::{
    PoolStateContext, WORKER_METRICS, WorkerMetrics,
};
use dynamo_worker_selection::{
    ConditionalDisaggConfig, SelectionConfig, WorkerCandidates, WorkerInputView, WorkerInputs,
    WorkerPicker, WorkerScorer, WorkerSelectionPolicy, WorkerSelectionPolicyError,
    WorkerSelectionRequest,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
struct WorkerEndpoint {
    worker_id: u64,
    grpc_endpoint: String,
    http_addr: Option<String>,
}

struct QfCustomMetricScorer {
    penalty_metric: MetricId,
    wait_metric: MetricId,
    thermal_metric: MetricId,
    weight_bits: Arc<AtomicU64>,
}

impl WorkerScorer for QfCustomMetricScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD | WORKER_METRICS
    }

    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        let weight = f64::from_bits(self.weight_bits.load(Ordering::Relaxed));
        for (cand, cost) in candidates.iter().zip(costs) {
            let penalty = cand
                .worker_metric(self.penalty_metric)
                .map_or(1_000.0, |s| s.value());
            let est_wait = cand
                .worker_metric(self.wait_metric)
                .map_or(0.0, |s| s.value());
            let thermal_bonus = cand
                .worker_metric(self.thermal_metric)
                .map_or(0.0, |s| s.value() * 0.01);
            *cost = (penalty * weight + est_wait - thermal_bonus).max(0.0);
        }
        Ok(())
    }
}

struct LowestCostPicker;

impl WorkerPicker for LowestCostPicker {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        Ok(input
            .candidates()
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.cost().total_cmp(&b.cost()))
            .map_or(0, |(idx, _)| idx))
    }
}

async fn probe_chat_completion(addr: &str, prompt: &str) -> Result<String> {
    let req_body = serde_json::json!({
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        // The worker can spend the first tokens on reasoning before emitting a reply.
        "max_tokens": 1024,
        "temperature": 0.0
    })
    .to_string();
    let mut stream = TcpStream::connect(addr)
        .await
        .with_context(|| format!("connecting to {addr}"))?;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_body}",
        req_body.len()
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let text = String::from_utf8(resp)?;
    let Some((head, resp_body)) = text.split_once("\r\n\r\n") else {
        bail!("malformed HTTP response from {addr}");
    };
    let status_line = head.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") {
        bail!("POST http://{addr}/v1/chat/completions returned `{status_line}`: {resp_body}");
    }
    let parsed: serde_json::Value = serde_json::from_str(resp_body)?;
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .with_context(|| {
            format!(
                "empty chat reply from {addr} (finish_reason={})",
                parsed["choices"][0]["finish_reason"]
            )
        })?;
    Ok(content.to_owned())
}

fn parse_workers() -> Result<Vec<WorkerEndpoint>> {
    let mut workers = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--worker" {
            let spec = args
                .next()
                .context("--worker requires id=grpc_endpoint[,http_addr]")?;
            let (id_str, rest) = spec
                .split_once('=')
                .context("--worker expects id=grpc_endpoint[,http_addr]")?;
            let worker_id: u64 = id_str.parse()?;
            let (grpc_raw, http_addr) = match rest.split_once(',') {
                Some((g, h)) => (g.to_string(), Some(h.to_string())),
                None => (rest.to_string(), None),
            };
            let grpc_endpoint =
                if grpc_raw.starts_with("http://") || grpc_raw.starts_with("https://") {
                    grpc_raw
                } else {
                    format!("http://{grpc_raw}")
                };
            workers.push(WorkerEndpoint {
                worker_id,
                grpc_endpoint,
                http_addr,
            });
        }
    }
    if workers.is_empty() {
        bail!(
            "usage: qwenjamin_data_layer_poc --worker 1=http://127.0.0.1:50151[,127.0.0.1:18101] --worker 2=http://127.0.0.1:50152[,127.0.0.1:18102]"
        );
    }
    Ok(workers)
}

fn make_select_request(req_id: &str) -> SelectRequest {
    SelectRequest {
        model_name: DEFAULT_MODEL_NAME.to_string(),
        routing_group: default_routing_group(),
        selection_id: Some(req_id.to_string()),
        prompt: PromptRequest {
            token_ids: Some(vec![1, 2, 3, 4, 5, 6, 7, 8]),
            mm_routing_info: None,
            block_mm_infos: None,
            block_hashes: None,
            sequence_hashes: None,
            isl_tokens: None,
            lora_name: None,
            cache_namespace: None,
            lookahead_tokens: None,
        },
        router_config_override: None,
        expected_output_tokens: Some(16),
        priority_jump: None,
        strict_priority: None,
        session_id: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
        advisory: false,
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let workers = parse_workers()?;
    println!("=== Dynamo DataLayer + qwenjamin-franklin Live gRPC Streaming POC ===");
    println!(
        "Configured {} live qwenjamin-franklin worker(s) over gRPC SubscribeMetrics:",
        workers.len()
    );
    for w in &workers {
        println!(
            "  worker_id={} metrics_grpc={} http={:?}",
            w.worker_id, w.grpc_endpoint, w.http_addr
        );
    }

    let bg_snapshots = Arc::new(AtomicU64::new(0));
    let bg_last_workers = Arc::new(AtomicU64::new(0));
    let bg_snapshots_factory = Arc::clone(&bg_snapshots);
    let bg_last_workers_factory = Arc::clone(&bg_last_workers);

    let policy_factory: WorkerSelectionPolicyFactory = Arc::new(move |context| {
        let mut handle = context
            .pool_state()
            .expect("SelectionCore must expose PoolStateHandle on policy context");
        let penalty_metric = handle
            .resolve_or_register_metric("qf_dummy_penalty_ms")
            .expect("metric registry has room");
        let wait_metric = handle
            .resolve_or_register_metric("qf_est_wait_ms")
            .expect("metric registry has room");
        let thermal_metric = handle
            .resolve_or_register_metric("qf_thermal_headroom_pct")
            .expect("metric registry has room");
        let weight_bits = Arc::new(AtomicU64::new(1.0_f64.to_bits()));

        let bg_weight = Arc::clone(&weight_bits);
        let bg_snaps = Arc::clone(&bg_snapshots_factory);
        let bg_wcount = Arc::clone(&bg_last_workers_factory);
        tokio::spawn(async move {
            while let Ok(snap) = handle.changed().await {
                bg_snaps.fetch_add(1, Ordering::Relaxed);
                bg_wcount.store(snap.len() as u64, Ordering::Relaxed);
                let mut min_p = f64::INFINITY;
                let mut max_p = f64::NEG_INFINITY;
                for row in snap.iter() {
                    if let Some(s) = row.metric(penalty_metric) {
                        min_p = min_p.min(s.value());
                        max_p = max_p.max(s.value());
                    }
                }
                if min_p.is_finite() && max_p.is_finite() && (max_p - min_p) > 20.0 {
                    bg_weight.store(2.0_f64.to_bits(), Ordering::Relaxed);
                } else {
                    bg_weight.store(1.0_f64.to_bits(), Ordering::Relaxed);
                }
            }
        });

        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            vec![Box::new(QfCustomMetricScorer {
                penalty_metric,
                wait_metric,
                thermal_metric,
                weight_bits,
            })],
            Box::new(LowestCostPicker),
        )
    });

    let cfg = RouterConfig {
        selection: SelectionConfig::default(),
        conditional_disagg: ConditionalDisaggConfig::default(),
        use_kv_events: false,
        track_prefill_tokens: true,
        assume_kv_reuse: true,
        queue_recheck_interval: Duration::from_secs(60),
        profiles: Arc::new(|_model: Option<&str>| {
            Ok(PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs))
        }),
    };
    let validated = cfg.validate()?;
    let cancel = CancellationToken::new();
    let core = SelectionCore::new(
        validated,
        1,
        cancel.clone(),
        None,
        policy_factory,
        SelectionHost::default(),
        WorkerType::Aggregated,
        true,
        SelectionCacheConfig::default(),
        Arc::new(TrackingHashContext::new(TrackingHashConfig::default())),
        IndexerPolicy::default(),
        None,
    );

    let partition_key = RoutingPartitionId::new(DEFAULT_MODEL_NAME, default_routing_group());

    for w in &workers {
        core.upsert_worker(WorkerRequest {
            worker_id: w.worker_id,
            model_name: DEFAULT_MODEL_NAME.to_string(),
            routing_group: default_routing_group(),
            endpoint: Some(w.grpc_endpoint.clone()),
            kv_events_endpoint: None,
            kv_events_endpoints: HashMap::new(),
            replay_endpoint: None,
            block_size: Some(16),
            data_parallel_start_rank: None,
            data_parallel_size: Some(1),
            max_num_batched_tokens: Some(1024),
            total_kv_blocks: Some(512),
            max_num_seqs: Some(4),
            cache_owner_capacity_blocks: None,
            stable_routing_id: None,
            lookahead_tokens: None,
            taints: HashSet::new(),
            topology_domains: HashMap::new(),
            kv_transfer_domain: None,
            kv_transfer_enforcement: None,
            kv_transfer_preferred_weight: None,
            router_hint_worker_type: None,
            router_hint_native_ids_worker_type: None,
            router_hint_source_control_endpoints: HashMap::new(),
            kv_event_source_mode: None,
            engine_owned_mm_identity: None,
            mm_request_cache_scope: None,
            idempotent_stores: None,
        })
        .await?;
    }

    let writer = core
        .data_layer_writer(&partition_key)
        .context("DataLayerWriter missing for initialized partition")?;

    // Open one gRPC server-streaming SubscribeMetrics subscription per worker (zero polling!).
    let mut ingest = MetricIngestManager::new(writer.clone(), cancel.clone());
    for w in &workers {
        ingest.spawn(GrpcMetricSource::new(
            WorkerWithDpRank::new(w.worker_id, 0),
            w.grpc_endpoint.clone(),
        ));
    }

    // Wait for initial server-pushed gRPC snapshots from all workers.
    let mut sub = writer.subscribe();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let snap = sub.latest();
        let all_present = workers.iter().all(|w| {
            snap.get(WorkerWithDpRank::new(w.worker_id, 0))
                .and_then(|r| r.metric_by_name("qf_dummy_penalty_ms"))
                .is_some()
        });
        if all_present {
            break;
        }
        tokio::time::timeout_at(deadline, sub.changed())
            .await
            .context("timed out waiting for initial gRPC SubscribeMetrics snapshots")??;
    }

    println!(
        "\n--- Phase 1: Initial server-pushed gRPC metrics from qwenjamin-franklin workers ---"
    );
    for w in &workers {
        let mut client = WorkerMetricsClient::connect(w.grpc_endpoint.clone()).await?;
        let batch = client
            .get_metrics(GetMetricsRequest {
                data_parallel_rank: Some(0),
            })
            .await?;
        println!(
            "  worker_id={} ({}) seq={} load=(run={}, q={}, kv={:?}/{:?}) metrics={:?}",
            w.worker_id,
            batch.worker_label,
            batch.sequence_number,
            batch.running_requests,
            batch.queued_requests,
            batch.used_kv_blocks,
            batch.total_kv_blocks,
            batch
                .metrics
                .iter()
                .map(|m| (m.name.as_str(), m.value))
                .collect::<Vec<_>>()
        );
    }

    let mut phase1_picks = Vec::new();
    for i in 0..5 {
        let sel = core
            .select(make_select_request(&format!("phase1-{i}")))
            .await?;
        phase1_picks.push(sel.worker_id);
    }
    println!("Phase 1 SelectionCore::select() x5 -> worker_ids={phase1_picks:?}");
    let winner1 = phase1_picks[0];
    assert!(
        phase1_picks.iter().all(|&id| id == winner1),
        "expected deterministic routing to lowest-penalty worker"
    );

    if let Some(http_addr) = workers
        .iter()
        .find(|w| w.worker_id == winner1)
        .and_then(|w| w.http_addr.as_deref())
    {
        let reply = probe_chat_completion(
            http_addr,
            "Reply with exactly three words: gRPC DataLayer works.",
        )
        .await?;
        println!(
            "Dispatched live prompt to Phase 1 winner worker_id={winner1} ({http_addr}) -> {reply:?}"
        );
    }

    // Phase 2: Flip dummy metrics via gRPC SetMetrics RPC -> server pushes immediately over
    // SubscribeMetrics stream (zero polling!) -> SelectionCore immediately reroutes!
    let next_target = workers
        .iter()
        .find(|w| w.worker_id != winner1)
        .context("need at least 2 workers to demonstrate dynamic rerouting")?;
    let prev_winner = workers.iter().find(|w| w.worker_id == winner1).unwrap();

    println!(
        "\n--- Phase 2: Flipping live metrics via gRPC SetMetrics (penalize worker_id={} -> 500.0, favor worker_id={} -> 1.5) ---",
        prev_winner.worker_id, next_target.worker_id
    );
    let mut prev_client = WorkerMetricsClient::connect(prev_winner.grpc_endpoint.clone()).await?;
    prev_client
        .set_metrics(SetMetricsRequest {
            metrics: vec![
                MetricEntry {
                    name: "qf_dummy_penalty_ms".to_string(),
                    value: 500.0,
                },
                MetricEntry {
                    name: "qf_est_wait_ms".to_string(),
                    value: 120.0,
                },
            ],
            urgent: true,
        })
        .await?;

    let mut next_client = WorkerMetricsClient::connect(next_target.grpc_endpoint.clone()).await?;
    next_client
        .set_metrics(SetMetricsRequest {
            metrics: vec![
                MetricEntry {
                    name: "qf_dummy_penalty_ms".to_string(),
                    value: 1.5,
                },
                MetricEntry {
                    name: "qf_est_wait_ms".to_string(),
                    value: 2.0,
                },
            ],
            urgent: true,
        })
        .await?;

    // Wait for server-pushed gRPC frames to land in DataLayer (typically <1 ms!).
    let flip_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let snap = sub.latest();
        let prev_val = snap
            .get(WorkerWithDpRank::new(prev_winner.worker_id, 0))
            .and_then(|r| r.metric_by_name("qf_dummy_penalty_ms"))
            .map(|s| s.value());
        let next_val = snap
            .get(WorkerWithDpRank::new(next_target.worker_id, 0))
            .and_then(|r| r.metric_by_name("qf_dummy_penalty_ms"))
            .map(|s| s.value());
        if prev_val == Some(500.0) && next_val == Some(1.5) {
            break;
        }
        tokio::time::timeout_at(flip_deadline, sub.changed())
            .await
            .context("timed out waiting for gRPC pushed metric flip")??;
    }

    let mut phase2_picks = Vec::new();
    for i in 0..5 {
        let sel = core
            .select(make_select_request(&format!("phase2-{i}")))
            .await?;
        phase2_picks.push(sel.worker_id);
    }
    println!("Phase 2 SelectionCore::select() x5 -> worker_ids={phase2_picks:?}");
    assert!(
        phase2_picks.iter().all(|&id| id == next_target.worker_id),
        "expected immediate reroute to worker_id={}, got {:?}",
        next_target.worker_id,
        phase2_picks
    );

    if let Some(http_addr) = next_target.http_addr.as_deref() {
        let reply = probe_chat_completion(
            http_addr,
            "Reply with exactly three words: Rerouted over gRPC.",
        )
        .await?;
        println!(
            "Dispatched live prompt to Phase 2 winner worker_id={} ({http_addr}) -> {reply:?}",
            next_target.worker_id
        );
    }

    let snap = sub.latest();
    println!("\n--- Phase 3: Columnar PoolSnapshot verification (gRPC push stream) ---");
    println!(
        "  PoolSnapshot seq={} workers={} custom_metric_columns={} bg_watcher_updates={} bg_observed_workers={}",
        snap.sequence(),
        snap.len(),
        snap.metric_columns().len(),
        bg_snapshots.load(Ordering::Relaxed),
        bg_last_workers.load(Ordering::Relaxed),
    );
    for row in snap.iter() {
        let p = row.metric_by_name("qf_dummy_penalty_ms").map(|s| s.value());
        let w = row.metric_by_name("qf_est_wait_ms").map(|s| s.value());
        let t = row
            .metric_by_name("qf_thermal_headroom_pct")
            .map(|s| s.value());
        println!(
            "  row worker_id={} dp={} kv_used={:?} penalty={:?} est_wait={:?} thermal={:?}",
            row.worker().worker_id,
            row.worker().dp_rank,
            row.kv_used_blocks(),
            p,
            w,
            t
        );
    }
    assert!(bg_snapshots.load(Ordering::Relaxed) >= 1);
    assert_eq!(
        bg_last_workers.load(Ordering::Relaxed) as usize,
        workers.len()
    );

    ingest.shutdown().await;
    cancel.cancel();
    println!(
        "\n=== POC SUCCEEDED: live qwenjamin-franklin gRPC SubscribeMetrics drove Dynamo DataLayer routing! ==="
    );
    Ok(())
}
