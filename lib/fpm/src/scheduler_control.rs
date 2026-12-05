// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generic router-to-worker scheduler control wire schema (`scheduler-control`).
//!
//! Carries extensible, engine-agnostic runtime steering commands such as
//! `set_priority` keyed by `(worker_id, dp_rank)` and ordered by a monotonic `seq`.
//! Kept separate from `/engine/control/*` HTTP lifecycle RPCs so high-rate,
//! latest-wins scheduler signals avoid HTTP/lock overhead on the hot path.

use serde::{Deserialize, Serialize};

pub const SCHEDULER_CONTROL_TOPIC: &str = "scheduler-control";
pub const SCHEDULER_CONTROL_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlScopeKindWire {
    Request,
    Session,
    Program,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerControlActionWire {
    SetPriority,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerControlWire {
    pub version: u32,
    pub worker_id: String,
    pub dp_rank: u32,
    pub seq: u64,
    pub scope_kind: ControlScopeKindWire,
    pub scope_id: String,
    pub action: SchedulerControlActionWire,
    pub priority: Option<i32>,
}

impl SchedulerControlWire {
    pub fn set_priority(
        worker_id: String,
        dp_rank: u32,
        seq: u64,
        scope_kind: ControlScopeKindWire,
        scope_id: String,
        priority: i32,
    ) -> Self {
        Self {
            version: SCHEDULER_CONTROL_VERSION,
            worker_id,
            dp_rank,
            seq,
            scope_kind,
            scope_id,
            action: SchedulerControlActionWire::SetPriority,
            priority: Some(priority),
        }
    }

    pub fn encode_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec_named(self)
    }

    pub fn decode_msgpack(bytes: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msgpack_round_trip_preserves_set_priority_command() {
        let cmd = SchedulerControlWire::set_priority(
            "worker-1".into(),
            0,
            42,
            ControlScopeKindWire::Request,
            "req-7".into(),
            1250,
        );
        let bytes = cmd.encode_msgpack().expect("encode");
        let decoded = SchedulerControlWire::decode_msgpack(&bytes).expect("decode");
        assert_eq!(decoded, cmd);
    }
}
