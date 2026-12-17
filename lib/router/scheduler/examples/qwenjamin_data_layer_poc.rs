// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live end-to-end POC: polls dummy custom metrics from live `qwenjamin-franklin` (`qf`) workers,
//! ingests them into Dynamo's `DataLayerWriter`, and proves a custom Dynamo routing policy reads
//! them on BOTH the request path (`WorkerInputs::WORKER_METRICS` + lent `&PoolSnapshot`) and the
//! background path (`PoolStateHandle::changed().await`), shifting live routing decisions as soon
//! as a worker's custom metrics flip.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use dynamo_admission::{PolicyProfile, RouterQueuePolicy};
use dynamo_kv_indexer::IndexerPolicy;
use dynamo_router_data_layer::MetricId;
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
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
struct WorkerEndpoint {
    worker_id: u64,
    metrics_addr: String,
    http_addr: Option<String>,
}

#[derive(Debug, Deserialize)]
struct QfEngineLoad {
    #[serde(default)]
    running_requests: u32,
    #[serde(default)]
    queued_requests: u32,
    #[serde(default)]
    used_kv_blocks: Option<u64>,
    #[serde(default)]
    total_kv_blocks: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct QfCustomMetricsPayload {
    worker_label: String,
    ready: bool,
    observed_at_ms: u64,
    revision: u64,
    engine_load: QfEngineLoad,
    metrics: BTreeMap<String, f64>,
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
                .map_or(1_000.0, |s| s.value);
            let est_wait = cand
                .worker_metric(self.wait_metric)
                .map_or(0.0, |s| s.value);
            let thermal_bonus = cand
                .worker_metric(self.thermal_metric)
                .map_or(0.0, |s| s.value * 0.01);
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

async fn http_json_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<String> {
    let mut stream = TcpStream::connect(addr)
        .await
        .with_context(|| format!("connecting to {addr}"))?;
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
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
        bail!("{method} http://{addr}{path} returned `{status_line}`: {resp_body}");
    }
    Ok(resp_body.to_string())
}

async fn fetch_qf_metrics(addr: &str) -> Result<QfCustomMetricsPayload> {
    let body = http_json_request(addr, "GET", "/v1/custom_metrics", None).await?;
    Ok(serde_json::from_str(&body)?)
}

async fn post_qf_metrics(addr: &str, updates: serde_json::Value) -> Result<QfCustomMetricsPayload> {
    let body = http_json_request(
        addr,
        "POST",
        "/v1/custom_metrics",
        Some(&updates.to_string()),
    )
    .await?;
    Ok(serde_json::from_str(&body)?)
}

async fn probe_chat_completion(addr: &str, prompt: &str) -> Result<String> {
    let req_body = serde_json::json!({
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 24,
        "temperature": 0.0
    });
    let body = http_json_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&req_body.to_string()),
    )
    .await?;
    let parsed: serde_json::Value = serde_json::from_str(&body)?;
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .or_else(|| parsed["choices"][0]["message"]["reasoning_content"].as_str())
        .unwrap_or("<empty>")
        .trim()
        .to_string();
    Ok(content)
}

fn parse_workers() -> Result<Vec<WorkerEndpoint>> {
    let mut workers = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--worker" {
            let spec = args
                .next()
                .context("--worker requires id=metrics_addr[,http_addr]")?;
            let (id_str, rest) = spec
                .split_once('=')
                .context("--worker expects id=metrics_addr[,http_addr]")?;
            let worker_id: u64 = id_str.parse()?;
            let (metrics_addr, http_addr) = match rest.split_once(',') {
                Some((m, h)) => (m.to_string(), Some(h.to_string())),
                None => (rest.to_string(), None),
            };
            workers.push(WorkerEndpoint {
                worker_id,
                metrics_addr,
                http_addr,
            });
        }
    }
    if workers.is_empty() {
        bail!(
            "usage: qwenjamin_data_layer_poc --worker 1=127.0.0.1:9101[,127.0.0.1:8101] --worker 2=127.0.0.1:9102[,127.0.0.1:8102]"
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
    println!("=== Dynamo DataLayer + qwenjamin-franklin Live POC ===");
    println!(
        "Configured {} live qwenjamin-franklin worker(s):",
        workers.len()
    );
    for w in &workers {
        println!(
            "  worker_id={} metrics=http://{} http={:?}",
            w.worker_id, w.metrics_addr, w.http_addr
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
        let penalty_metric = handle.resolve_or_register_metric("qf_dummy_penalty_ms");
        let wait_metric = handle.resolve_or_register_metric("qf_est_wait_ms");
        let thermal_metric = handle.resolve_or_register_metric("qf_thermal_headroom_pct");
        let weight_bits = Arc::new(AtomicU64::new(1.0_f64.to_bits()));

        let bg_weight = Arc::clone(&weight_bits);
        let bg_snaps = Arc::clone(&bg_snapshots_factory);
        let bg_wcount = Arc::clone(&bg_last_workers_factory);
        tokio::spawn(async move {
            while let Ok(snap) = handle.changed().await {
                bg_snaps.fetch_add(1, Ordering::Relaxed);
                bg_wcount.store(snap.len() as u64, Ordering::Relaxed);
                // Compute pool-wide spread of qf_dummy_penalty_ms across ALL workers (even idle/busy).
                let mut min_p = f64::INFINITY;
                let mut max_p = f64::NEG_INFINITY;
                for row in snap.iter() {
                    if let Some(s) = row.metric(penalty_metric) {
                        min_p = min_p.min(s.value);
                        max_p = max_p.max(s.value);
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

    // Register every live qwenjamin-franklin worker in Dynamo's SelectionCore.
    for w in &workers {
        core.upsert_worker(WorkerRequest {
            worker_id: w.worker_id,
            model_name: DEFAULT_MODEL_NAME.to_string(),
            routing_group: default_routing_group(),
            endpoint: Some(format!("http://{}", w.metrics_addr)),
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

    // Background poller: reads live `/v1/custom_metrics` from each qwenjamin-franklin worker
    // and writes directly into Dynamo's `DataLayerWriter`.
    let poll_workers = workers.clone();
    let poll_writer = writer.clone();
    let poll_cancel = cancel.clone();
    let poller = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(50));
        loop {
            tokio::select! {
                _ = poll_cancel.cancelled() => break,
                _ = ticker.tick() => {
                    for w in &poll_workers {
                        if let Ok(payload) = fetch_qf_metrics(&w.metrics_addr).await {
                            let rank = WorkerWithDpRank::new(w.worker_id, 0);
                            if let Some(used) = payload.engine_load.used_kv_blocks {
                                poll_writer.set_kv_used_blocks(rank, used, payload.observed_at_ms);
                            }
                            for (name, val) in &payload.metrics {
                                poll_writer.set_custom_metric_by_name(
                                    rank,
                                    name,
                                    *val,
                                    payload.observed_at_ms,
                                    true,
                                );
                            }
                        }
                    }
                }
            }
        }
    });

    // Wait for initial poll from all live qf workers.
    tokio::time::sleep(Duration::from_millis(200)).await;

    println!("\n--- Phase 1: Initial live custom metrics from qwenjamin-franklin workers ---");
    for w in &workers {
        let p = fetch_qf_metrics(&w.metrics_addr).await?;
        println!(
            "  worker_id={} ({}) ready={} rev={} load=(run={}, q={}, kv={:?}/{:?}) metrics={:?}",
            w.worker_id,
            p.worker_label,
            p.ready,
            p.revision,
            p.engine_load.running_requests,
            p.engine_load.queued_requests,
            p.engine_load.used_kv_blocks,
            p.engine_load.total_kv_blocks,
            p.metrics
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
            "Reply with exactly three words: Dynamo DataLayer works.",
        )
        .await?;
        println!(
            "Dispatched live prompt to Phase 1 winner worker_id={winner1} ({http_addr}) -> {reply:?}"
        );
    }

    // Phase 2: Dynamically flip dummy metrics on the live qwenjamin-franklin workers!
    let next_target = workers
        .iter()
        .find(|w| w.worker_id != winner1)
        .context("need at least 2 workers to demonstrate dynamic rerouting")?;
    let prev_winner = workers.iter().find(|w| w.worker_id == winner1).unwrap();

    println!(
        "\n--- Phase 2: Flipping live dummy metrics via POST /v1/custom_metrics (penalize worker_id={} -> 500.0, favor worker_id={} -> 1.5) ---",
        prev_winner.worker_id, next_target.worker_id
    );
    post_qf_metrics(
        &prev_winner.metrics_addr,
        serde_json::json!({ "qf_dummy_penalty_ms": 500.0, "qf_est_wait_ms": 120.0 }),
    )
    .await?;
    post_qf_metrics(
        &next_target.metrics_addr,
        serde_json::json!({ "qf_dummy_penalty_ms": 1.5, "qf_est_wait_ms": 2.0 }),
    )
    .await?;

    // Wait for poller to ingest updated custom metrics into Dynamo's DataLayer.
    tokio::time::sleep(Duration::from_millis(200)).await;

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
            "Reply with exactly three words: Rerouted to worker.",
        )
        .await?;
        println!(
            "Dispatched live prompt to Phase 2 winner worker_id={} ({http_addr}) -> {reply:?}",
            next_target.worker_id
        );
    }

    // Phase 3: Print PoolSnapshot observed through PoolStateHandle.
    let snap = writer.subscribe().latest();
    println!("\n--- Phase 3: Columnar PoolSnapshot verification ---");
    println!(
        "  PoolSnapshot seq={} workers={} custom_metric_columns={} bg_watcher_updates={} bg_observed_workers={}",
        snap.sequence,
        snap.len(),
        snap.custom_metrics.len(),
        bg_snapshots.load(Ordering::Relaxed),
        bg_last_workers.load(Ordering::Relaxed),
    );
    for row in snap.iter() {
        let p = row.metric_by_name("qf_dummy_penalty_ms").map(|s| s.value);
        let w = row.metric_by_name("qf_est_wait_ms").map(|s| s.value);
        let t = row
            .metric_by_name("qf_thermal_headroom_pct")
            .map(|s| s.value);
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

    cancel.cancel();
    let _ = poller.await;
    println!(
        "\n=== POC SUCCEEDED: live qwenjamin-franklin dummy metrics drove Dynamo DataLayer routing! ==="
    );
    Ok(())
}
