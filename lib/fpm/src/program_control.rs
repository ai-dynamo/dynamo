// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generic router-to-worker program control wire schema (`program-control` topic).
//!
//! Carries versioned, engine-agnostic runtime control commands (starting with
//! `set_priority`) addressed by scope (`request`, `session`, `program`) and
//! monotonic sequence number `seq`.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Event-plane / control-plane topic for router-to-worker program control commands.
pub const PROGRAM_CONTROL_TOPIC: &str = "program-control";

/// Wire schema version for [`ProgramControlWire`].
pub const PROGRAM_CONTROL_VERSION: u32 = 1;

/// Scope kind targeted by a [`ProgramControlWire`] command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlScopeKindWire {
    Request,
    Session,
    Program,
}

/// Control action carried by a [`ProgramControlWire`] command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramControlActionWire {
    SetPriority,
}

/// One router-to-worker runtime control command encoded as msgpack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramControlWire {
    pub version: u32,
    pub worker_id: String,
    pub dp_rank: u32,
    pub seq: u64,
    pub scope_kind: ControlScopeKindWire,
    pub scope_id: String,
    pub action: ProgramControlActionWire,
    pub priority: Option<i32>,
}

impl ProgramControlWire {
    pub fn set_priority(
        worker_id: impl Into<String>,
        dp_rank: u32,
        seq: u64,
        scope_kind: ControlScopeKindWire,
        scope_id: impl Into<String>,
        priority: i32,
    ) -> Self {
        Self {
            version: PROGRAM_CONTROL_VERSION,
            worker_id: worker_id.into(),
            dp_rank,
            seq,
            scope_kind,
            scope_id: scope_id.into(),
            action: ProgramControlActionWire::SetPriority,
            priority: Some(priority),
        }
    }

    pub fn to_msgpack(&self) -> Result<Vec<u8>> {
        Ok(rmp_serde::to_vec_named(self)?)
    }

    pub fn from_msgpack(bytes: &[u8]) -> Result<Self> {
        Ok(rmp_serde::from_slice(bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msgpack_round_trip_preserves_set_priority_command() {
        let cmd = ProgramControlWire::set_priority(
            "worker-1",
            0,
            17,
            ControlScopeKindWire::Request,
            "req-42",
            250,
        );
        let encoded = cmd.to_msgpack().expect("encode program control");
        let decoded = ProgramControlWire::from_msgpack(&encoded).expect("decode program control");
        assert_eq!(decoded, cmd);
    }
}
