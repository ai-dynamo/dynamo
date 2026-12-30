// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use crate::request_trace::RequestReplayMetrics;
use crate::request_trace::RequestTraceEventSource;
use crate::request_trace::RequestTracePayload;
use dynamo_frontend_protocols::request_state::tracker::RequestTracker;
use dynamo_frontend_protocols::worker::preprocessor::AgentContext;

use super::RequestTraceEventType;
use super::RequestTraceMetrics;
use super::RequestTraceRecord;
use super::RequestTraceRouterSelection;
use super::RequestTraceSchema;
use super::RequestTraceWorkerInfo;
use super::publish;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_worker_selection::host::SelectionTrace;

fn unix_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn sanitize_finite(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite())
}

fn sanitize_request(request: &mut RequestTraceMetrics) {
    request.prefill_wait_time_ms = sanitize_finite(request.prefill_wait_time_ms);
    request.prefill_time_ms = sanitize_finite(request.prefill_time_ms);
    request.ttft_ms = sanitize_finite(request.ttft_ms);
    request.total_time_ms = sanitize_finite(request.total_time_ms);
    request.avg_itl_ms = sanitize_finite(request.avg_itl_ms);
    request.kv_hit_rate = sanitize_finite(request.kv_hit_rate);
    request.kv_transfer_estimated_latency_ms =
        sanitize_finite(request.kv_transfer_estimated_latency_ms);
}

fn event_time_unix_ms_from_request(request: &RequestTraceMetrics) -> u64 {
    request
        .request_received_ms
        .map_or_else(unix_time_ms, |received_ms| {
            request
                .total_time_ms
                .map(|ms| received_ms.saturating_add(ms.max(0.0).round() as u64))
                .unwrap_or(received_ms)
        })
}

pub(crate) fn emit_request_end(
    request_id: String,
    x_request_id: Option<String>,
    model: String,
    tracker: &RequestTracker,
    replay: RequestReplayMetrics,
) {
    let timing = tracker.get_timing_info();
    let event_time_unix_ms = timing.total_time_ms.map_or_else(unix_time_ms, |elapsed| {
        timing
            .request_received_ms
            .saturating_add(elapsed.max(0.0).round() as u64)
    });
    let worker = tracker
        .get_worker_info()
        .map(|worker| RequestTraceWorkerInfo {
            prefill_worker_id: worker.prefill_worker_id,
            prefill_dp_rank: worker.prefill_dp_rank,
            decode_worker_id: worker.decode_worker_id,
            decode_dp_rank: worker.decode_dp_rank,
        });

    let mut request = RequestTraceMetrics {
        request_id,
        x_request_id,
        model: Some(model),
        input_tokens: tracker.isl_tokens().map(|v| v as u64),
        output_tokens: Some(tracker.osl_tokens()),
        cached_tokens: tracker.cached_tokens().map(|v| v as u64),
        request_received_ms: Some(timing.request_received_ms),
        prefill_wait_time_ms: timing.prefill_wait_time_ms,
        prefill_time_ms: timing.prefill_time_ms,
        ttft_ms: timing.ttft_ms,
        total_time_ms: timing.total_time_ms,
        avg_itl_ms: tracker.avg_itl_ms(),
        kv_hit_rate: timing.kv_hit_rate,
        kv_transfer_estimated_latency_ms: timing.kv_transfer_estimated_latency_ms,
        queue_depth: timing.router_queue_depth.map(|v| v as u64),
        worker,
        replay: Some(replay),
        finish_reason_metadata: None,
    };
    sanitize_request(&mut request);

    publish(RequestTraceRecord {
        schema: RequestTraceSchema::V1,
        event_type: RequestTraceEventType::RequestEnd,
        event_time_unix_ms,
        event_source: None,
        agent_context: None,
        request: Some(request),
        tool: None,
        selection: None,
        payload: None,
    });
}

pub(crate) fn emit_agent_request_end(
    agent_context: AgentContext,
    mut request: RequestTraceMetrics,
) {
    sanitize_request(&mut request);
    publish(RequestTraceRecord {
        schema: RequestTraceSchema::V1,
        event_type: RequestTraceEventType::RequestEnd,
        event_time_unix_ms: event_time_unix_ms_from_request(&request),
        event_source: Some(RequestTraceEventSource::Dynamo),
        agent_context: Some(agent_context),
        request: Some(request),
        tool: None,
        selection: None,
        payload: None,
    });
}

pub(crate) fn emit_request_payload(payload: RequestTracePayload, event_time_unix_ms: u64) {
    publish(RequestTraceRecord {
        schema: RequestTraceSchema::V1,
        event_type: RequestTraceEventType::RequestPayload,
        event_time_unix_ms,
        event_source: Some(RequestTraceEventSource::Dynamo),
        agent_context: None,
        request: None,
        tool: None,
        selection: None,
        payload: Some(payload),
    });
}

/// Publish one `router_selection` row. Runs on the routing task, never on the
/// scheduler actor; building the candidate list is O(retained rows).
pub fn emit_router_selection(
    request_id: &str,
    worker_type: &'static str,
    selected: WorkerWithDpRank,
    trace: SelectionTrace,
) {
    let SelectionTrace {
        candidate_count,
        pinned,
        mut rows,
    } = trace;
    // Sort on the routing task; the scheduler actor hands the rows over unordered.
    rows.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
    let candidates = rows
        .iter()
        .map(|row| (row.worker.worker_id, row.worker.dp_rank, row.cost))
        .collect();
    // A column no candidate filled is omitted, so cost-only policies keep the old shape.
    fn aligned_or_empty<T>(values: Vec<Option<T>>) -> Vec<Option<T>> {
        if values.iter().any(Option::is_some) {
            values
        } else {
            Vec::new()
        }
    }
    let candidate_overlap_blocks =
        aligned_or_empty(rows.iter().map(|row| row.overlap_blocks).collect());
    let candidate_active_prefill_tokens =
        aligned_or_empty(rows.iter().map(|row| row.active_prefill_tokens).collect());
    publish(RequestTraceRecord {
        schema: RequestTraceSchema::V1,
        event_type: RequestTraceEventType::RouterSelection,
        event_time_unix_ms: unix_time_ms(),
        event_source: Some(RequestTraceEventSource::Dynamo),
        agent_context: None,
        request: None,
        tool: None,
        payload: None,
        selection: Some(RequestTraceRouterSelection {
            request_id: request_id.to_string(),
            worker_type: worker_type.to_string(),
            pinned,
            candidate_count: candidate_count as u64,
            selected: Some((selected.worker_id, selected.dp_rank)),
            candidates,
            candidate_overlap_blocks,
            candidate_active_prefill_tokens,
        }),
    });
}

pub(crate) fn publish_tool_record(record: RequestTraceRecord) {
    if !super::config::capture_enabled() || !super::config::policy().emit_tool_records() {
        return;
    }

    if let Err(error) = validate_tool_record(&record) {
        tracing::warn!(
            %error,
            event_type = ?record.event_type,
            "dropping invalid request trace tool record"
        );
        return;
    }

    publish(record);
}

pub(crate) fn validate_tool_record(record: &RequestTraceRecord) -> anyhow::Result<()> {
    if record.schema != RequestTraceSchema::V1 {
        anyhow::bail!("unsupported request trace schema: {:?}", record.schema);
    }
    if record.event_source != Some(RequestTraceEventSource::Harness) {
        anyhow::bail!(
            "request trace tool records must be harness-originated, got {:?}",
            record.event_source
        );
    }
    if !record.event_type.is_tool_event() {
        anyhow::bail!("expected tool event, got {:?}", record.event_type);
    }
    if record.agent_context.is_none() {
        anyhow::bail!("missing agent_context");
    }
    let Some(tool) = record.tool.as_ref() else {
        anyhow::bail!("missing tool payload");
    };
    if tool.duration_ms.is_some_and(|value| !value.is_finite()) {
        anyhow::bail!("tool duration_ms must be finite");
    }
    if record.request.is_some() {
        anyhow::bail!("tool event must not include request metrics");
    }
    if record.payload.is_some() {
        anyhow::bail!("tool event must not include request payload");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_trace::BUS;
    use crate::request_trace::RequestTraceToolEvent;

    #[test]
    fn router_selection_preserves_each_pick_across_retries() {
        use dynamo_worker_selection::SelectionTraceRow;
        use tokio::sync::broadcast::error::TryRecvError;

        BUS.init(16);
        let mut rx = BUS.subscribe();
        let row = |rank, cost| SelectionTraceRow {
            worker: WorkerWithDpRank::new(7, rank),
            cost,
            overlap_blocks: None,
            active_prefill_tokens: None,
        };
        // The first pick costs more than the rank chosen on retry.
        for rank in [1, 0] {
            emit_router_selection(
                "retry-selection",
                "decode",
                WorkerWithDpRank::new(7, rank),
                SelectionTrace {
                    candidate_count: 2,
                    pinned: false,
                    rows: vec![row(1, 2.0), row(0, 1.0)],
                },
            );
        }

        let mut picks = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(record) => {
                    if let Some(selection) = record
                        .selection
                        .filter(|s| s.request_id == "retry-selection")
                    {
                        assert_eq!(selection.candidates, [(7, 0, 1.0), (7, 1, 2.0)]);
                        picks.push(selection.selected);
                    }
                }
                Err(TryRecvError::Lagged(_)) => continue,
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        assert_eq!(picks, [Some((7, 1)), Some((7, 0))]);
    }

    #[tokio::test]
    async fn emits_tracker_timing_lengths_and_hashes() {
        BUS.init(16);
        let mut rx = BUS.subscribe();
        let tracker = RequestTracker::new();
        tracker.record_isl(8, Some(4));
        tracker.record_kv_hit(2.0, 4);
        tracker.record_osl(7);
        tracker.record_finish();

        emit_request_end(
            "req-1".to_string(),
            Some("client-1".to_string()),
            "test-model".to_string(),
            &tracker,
            RequestReplayMetrics {
                trace_block_size: 2,
                input_length: 3,
                input_sequence_hashes: vec![11, 22],
            },
        );

        let record = loop {
            let record = rx.recv().await.unwrap();
            if record
                .request
                .as_ref()
                .is_some_and(|request| request.request_id == "req-1")
            {
                break record;
            }
        };
        let request = record.request.as_ref().expect("request payload");
        assert_eq!(request.request_id, "req-1");
        assert_eq!(request.x_request_id.as_deref(), Some("client-1"));
        assert_eq!(request.model.as_deref(), Some("test-model"));
        assert_eq!(request.input_tokens, Some(8));
        assert_eq!(request.output_tokens, Some(7));
        assert_eq!(request.cached_tokens, Some(4));
        assert_eq!(request.kv_hit_rate, Some(0.5));
        assert_eq!(
            request.request_received_ms,
            Some(tracker.request_received_epoch_ms())
        );
        assert!(
            record.event_time_unix_ms
                >= request
                    .request_received_ms
                    .expect("request received timestamp")
        );
        assert_eq!(
            request
                .replay
                .as_ref()
                .expect("replay metrics")
                .input_length,
            3
        );
    }

    #[test]
    fn rejects_non_finite_tool_duration() {
        let mut record = RequestTraceRecord {
            schema: RequestTraceSchema::V1,
            event_type: RequestTraceEventType::ToolEnd,
            event_time_unix_ms: 2_000,
            event_source: Some(RequestTraceEventSource::Harness),
            agent_context: Some(AgentContext {
                session_id: "root".to_string(),
                parent_session_id: None,
                session_final: None,
                agent_headers: Default::default(),
                input_trigger: None,
            }),
            request: None,
            tool: Some(RequestTraceToolEvent {
                tool_call_id: "tool-1".to_string(),
                tool_class: "web_search".to_string(),
                started_at_unix_ms: None,
                ended_at_unix_ms: None,
                duration_ms: Some(f64::NAN),
                status: None,
                output_bytes: None,
                output_tokens: None,
                tool_name_hash: None,
                error_type: None,
            }),
            payload: None,
            selection: None,
        };

        let err = validate_tool_record(&record).expect_err("NaN duration should fail validation");
        assert!(err.to_string().contains("tool duration_ms must be finite"));

        record.tool.as_mut().expect("tool payload").duration_ms = Some(f64::INFINITY);
        let err =
            validate_tool_record(&record).expect_err("infinite duration should fail validation");
        assert!(err.to_string().contains("tool duration_ms must be finite"));
    }
}
