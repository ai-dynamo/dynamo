// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Versioned, language-neutral observations; engine work is charged only after acceptance.

use super::{DuruError, Result};
use serde::{Deserialize, Serialize};

pub const MAX_PENDING_EVENTS: usize = 262_144;
pub const MAX_IDENTITIES: usize = 100_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    pub sequence: u64,
    pub time: f64,
    #[serde(flatten)]
    pub data: EventData,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum EventData {
    Header {
        schema: u32,
    },
    #[serde(alias = "u_clock")]
    Watermark,
    #[serde(alias = "footer")]
    StreamEnd,
    RequestArrived {
        request_id: String,
        program_id: String,
        root: String,
        agent: String,
        prompt_tokens: usize,
        /// Exact reusable prefix from this agent's logical history at ingress.
        standalone_cached_tokens: usize,
    },
    /// Cumulative host-visible tokens. A repeated or older count has no new work.
    OutputProgress {
        request_id: String,
        output_tokens: usize,
    },
    RequestDispatched {
        request_id: String,
    },
    RequestDispatchRejected {
        request_id: String,
    },
    RequestCompleted {
        request_id: String,
    },
    RequestFailed {
        request_id: String,
    },
    RequestCancelled {
        request_id: String,
    },
    AgentEnd {
        program_id: String,
    },
    AgentGroupEnd {
        root: String,
    },
    AcceptedOutput {
        steps: Vec<Work>,
    },
    WorkerRequestFinished {
        requests: Vec<Identity>,
    },
}

impl EventData {
    /// Heap storage retained while a captured record waits for the accounting thread.
    pub(crate) fn retained_bytes(&self) -> usize {
        let identity = |id: &Identity| {
            id.client_request_id.capacity()
                + id.root.as_ref().map_or(0, String::capacity)
                + id.agent.as_ref().map_or(0, String::capacity)
        };
        std::mem::size_of::<Event>()
            + match self {
                Self::RequestArrived {
                    request_id,
                    program_id,
                    root,
                    agent,
                    ..
                } => {
                    request_id.capacity()
                        + program_id.capacity()
                        + root.capacity()
                        + agent.capacity()
                }
                Self::OutputProgress { request_id, .. }
                | Self::RequestDispatched { request_id }
                | Self::RequestDispatchRejected { request_id }
                | Self::RequestCompleted { request_id }
                | Self::RequestFailed { request_id }
                | Self::RequestCancelled { request_id } => request_id.capacity(),
                Self::AgentEnd { program_id } => program_id.capacity(),
                Self::AgentGroupEnd { root } => root.capacity(),
                Self::AcceptedOutput { steps } => {
                    steps.capacity() * std::mem::size_of::<Work>()
                        + steps.iter().map(|s| identity(&s.identity)).sum::<usize>()
                }
                Self::WorkerRequestFinished { requests } => {
                    requests.capacity() * std::mem::size_of::<Identity>()
                        + requests.iter().map(identity).sum::<usize>()
                }
                Self::Header { .. } | Self::Watermark | Self::StreamEnd => 0,
            }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Identity {
    pub client_request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Work {
    #[serde(flatten)]
    pub identity: Identity,
    pub scheduled_at: f64,
    pub end: f64,
    pub phase: Phase,
    pub p: usize,
    pub d: usize,
    pub k: usize,
    pub generated_tokens: usize,
    pub accepted: bool,
}

#[derive(Default, Debug)]
pub struct StreamProgress {
    pub sequence: u64,
    pub received_through: f64,
    pub closed: bool,
}

impl StreamProgress {
    pub fn observe(&mut self, event: &Event) -> Result<()> {
        if self.closed || event.sequence != self.sequence + 1 {
            return Err(DuruError("sequence gap or record after stream_end".into()));
        }
        if !event.time.is_finite() || event.time < self.received_through {
            return Err(DuruError("invalid or regressing producer timestamp".into()));
        }
        if self.sequence == 0 && !matches!(event.data, EventData::Header { schema: 1 }) {
            return Err(DuruError("producer must start with schema 1 header".into()));
        }
        if self.sequence != 0 && matches!(event.data, EventData::Header { .. }) {
            return Err(DuruError("duplicate producer header".into()));
        }
        if let EventData::AcceptedOutput { steps } = &event.data
            && steps.iter().any(|s| {
                !s.end.is_finite()
                    || !s.scheduled_at.is_finite()
                    || s.end < self.received_through
                    || s.end > event.time
                    || s.scheduled_at > s.end
                    || s.p == 0
                    || s.d.checked_add(s.p) != Some(s.k)
            })
        {
            return Err(DuruError("invalid accepted-work interval or shape".into()));
        }
        self.sequence = event.sequence;
        self.received_through = event.time;
        self.closed = matches!(event.data, EventData::StreamEnd);
        Ok(())
    }
}

/// Same clock domain as Python time.monotonic(), shared across local processes.
#[cfg(target_os = "linux")]
pub fn monotonic_seconds() -> f64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: clock_gettime writes one initialized timespec through a valid stack pointer.
    let result = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut time) };
    assert_eq!(result, 0, "CLOCK_MONOTONIC unavailable");
    time.tv_sec as f64 + time.tv_nsec as f64 * 1e-9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_events_write_clear_names_and_read_legacy_traces() {
        for (legacy, current) in [("u_clock", "watermark"), ("footer", "stream_end")] {
            for name in [legacy, current] {
                let event: EventData =
                    serde_json::from_value(serde_json::json!({"event": name})).unwrap();
                assert_eq!(serde_json::to_value(event).unwrap()["event"], current);
            }
        }
    }

    #[test]
    fn stream_rejects_gaps_regressions_and_records_after_stream_end() {
        let mut stream = StreamProgress::default();
        stream
            .observe(&Event {
                sequence: 1,
                time: 1.0,
                data: EventData::Header { schema: 1 },
            })
            .unwrap();
        assert!(
            stream
                .observe(&Event {
                    sequence: 3,
                    time: 2.0,
                    data: EventData::Watermark
                })
                .is_err()
        );
        assert!(
            stream
                .observe(&Event {
                    sequence: 2,
                    time: 0.5,
                    data: EventData::Watermark
                })
                .is_err()
        );
        stream
            .observe(&Event {
                sequence: 2,
                time: 2.0,
                data: EventData::StreamEnd,
            })
            .unwrap();
        assert!(
            stream
                .observe(&Event {
                    sequence: 3,
                    time: 3.0,
                    data: EventData::Watermark
                })
                .is_err()
        );
    }
}
