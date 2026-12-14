// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward an OpenPI observation to the scheduler and encode its response.
use std::time::{Duration, Instant};

use bytes::Bytes;
use dynamo_backend_common::experimental::actions::{
    ActionFrame, PolicyObservation, tagged_policy_reply,
};
use tonic::transport::Channel;

use crate::wire::Observation;

const INTERNAL_ERROR: u16 = 1011;

pub(super) struct PolicyRequest {
    observation: Observation,
    tagged: bool,
}

impl From<PolicyObservation> for PolicyRequest {
    fn from(input: PolicyObservation) -> Self {
        Self {
            tagged: input.tagged,
            observation: Observation {
                request_id: input.request_id,
                robot: input.robot,
                episode: input.episode,
                tick: input.tick,
                remaining_ms: input.remaining_ms,
                observation: input.observation,
                client_rtt_ms: input.client_rtt_ms,
                replan_interval_ms: input.replan_interval_ms,
            },
        }
    }
}

impl PolicyRequest {
    #[cfg(test)]
    pub fn decode(frame: ActionFrame, session: &str, tick: u64) -> Result<Self, ActionFrame> {
        PolicyObservation::decode(frame, session, tick).map(Self::from)
    }

    /// `unbudgeted` bounds a request that carries no `remaining_ms`, which includes every
    /// stock request. `client_budget_ms` keeps tonic's client-side timeout at the caller's full
    /// deadline while `self.observation.remaining_ms` carries the RTT-adjusted server budget so
    /// completed replies on the WAN return leg are never cancelled in flight.
    pub async fn predict(
        self,
        channel: Channel,
        unbudgeted: Duration,
        client_budget_ms: Option<u32>,
    ) -> ActionFrame {
        let id = self.observation.request_id.clone();
        let mut request = tonic::Request::new(self.observation);
        let budget = match client_budget_ms.or(request.get_ref().remaining_ms) {
            Some(ms) => {
                let budget = Duration::from_millis(ms.into());
                request.set_timeout(budget);
                budget
            }
            None => unbudgeted,
        };
        let deadline = Instant::now() + budget;
        let reply = match tokio::time::timeout(budget, crate::predict::send(channel, request)).await
        {
            Ok(reply) => reply,
            Err(_) => Err(tonic::Status::deadline_exceeded(
                "no reply within the budget",
            )),
        };
        let (status, data) = match reply {
            Ok(reply) => {
                let reply = reply.into_inner();
                if reply.request_id != id {
                    return close(INTERNAL_ERROR, "scheduler response ID mismatch");
                }
                if !self.tagged {
                    return ActionFrame::binary(reply.action);
                }
                ("ok", reply.action)
            }
            Err(error) => {
                let status = match error.code() {
                    tonic::Code::ResourceExhausted => "busy",
                    tonic::Code::DeadlineExceeded => "deadline_exceeded",
                    tonic::Code::Cancelled if Instant::now() >= deadline => "deadline_exceeded",
                    tonic::Code::Aborted => "superseded",
                    tonic::Code::InvalidArgument => "invalid_argument",
                    _ => "unavailable",
                };
                if !self.tagged {
                    return ActionFrame::text(format!("policy scheduler: {status}"));
                }
                (status, Bytes::new())
            }
        };
        tagged_policy_reply(&id, status, &data)
    }
}

fn close(code: u16, reason: &str) -> ActionFrame {
    ActionFrame::close(Some(code), Some(reason.into()))
}
