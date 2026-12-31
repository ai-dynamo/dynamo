// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The client side of an offline replay: what a request carries beside its tokens, and what its
//! sender does when a request classifier refuses it.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::sync::Arc;

use aisim_core::replay::ReplayRequestContext;
use aisim_core::replay::loadgen::CLIENT_METADATA_KEY;
use anyhow::{Context, Result};
use dynamo_router_protocol::session::SessionContext;
use rustc_hash::FxHashMap;
use serde::Deserialize;
use uuid::Uuid;

use super::PendingRequest;

const METADATA_HEADER_PREFIX: &str = "x-dynamo-meta-";
const HINT_HEADER_PREFIX: &str = "x-dynamo-hint-";
const TURN_ID_HEADER: &str = "x-dynamo-turn-id";

/// What a live frontend reads from the headers and hints of one request.
#[derive(Debug, Default, PartialEq)]
pub(super) struct ClientRequest {
    pub(super) session: Option<SessionContext>,
    /// Each `x-dynamo-meta-<key>` header under its key.
    pub(super) metadata: BTreeMap<String, String>,
    /// `nvext.agent_hints.osl`: the only output length that a live router knows in advance.
    pub(super) expected_output_tokens: Option<u32>,
}

impl ClientRequest {
    /// `None` for a request without client headers, as in a plain trace.
    pub(super) fn read(context: &ReplayRequestContext) -> Option<Self> {
        let client = context.metadata.get(CLIENT_METADATA_KEY)?;
        let mut agent_headers = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut session_id = None;
        let mut parent_session_id = None;
        let mut session_final = None;
        for (name, value) in client.get("headers")?.as_object()? {
            let Some(value) = value.as_str().map(str::trim).filter(|v| !v.is_empty()) else {
                continue;
            };
            let name = name.to_ascii_lowercase();
            if let Some(key) = name.strip_prefix(METADATA_HEADER_PREFIX) {
                metadata.insert(key.to_owned(), value.to_owned());
            } else if name == TURN_ID_HEADER || name.starts_with(HINT_HEADER_PREFIX) {
                agent_headers.insert(name, vec![value.to_owned()]);
            } else {
                match name.as_str() {
                    "x-dynamo-session-id" => session_id = Some(value.to_owned()),
                    "x-dynamo-parent-session-id" => parent_session_id = Some(value.to_owned()),
                    "x-dynamo-session-final" => {
                        session_final = Some(value.eq_ignore_ascii_case("true"));
                    }
                    _ => {}
                }
            }
        }
        let hint = |name: &str| {
            let value = client.get("nvext")?.get("agent_hints")?.get(name)?;
            u32::try_from(value.as_u64()?).ok()
        };
        // AISim's client still sends what it expects of the session's next turn in the body.
        // The router reads such hints from headers only.
        for (hint_name, header) in [
            ("next_request_ms", "next-request-ms"),
            ("next_new_tokens", "next-new-tokens"),
        ] {
            if let Some(value) = hint(hint_name) {
                agent_headers
                    .entry(format!("{HINT_HEADER_PREFIX}{header}"))
                    .or_insert_with(|| vec![value.to_string()]);
            }
        }
        let session = session_id.map(|id| {
            SessionContext::new(id, parent_session_id, session_final, None)
                .with_agent_headers(Arc::new(agent_headers))
        });
        Some(Self {
            session,
            metadata,
            expected_output_tokens: hint("osl"),
        })
    }

    pub(super) fn policy_class(&self) -> Option<&str> {
        self.metadata.get("policy-class").map(String::as_str)
    }
}

/// Why the router answered a request with an error the client can retry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// `classify` returned an error.
    Classify,
    /// The request waited in the queue past its deadline.
    Expired,
}

/// The senders of the replayed requests. A user of a users schedule sends a refused request
/// again after 2 s, then after twice the last wait up to 30 s, until the schedule's horizon.
/// Other traffic has no such client: a refused request ends as rejected.
#[derive(Default)]
pub(super) struct ReplayClients {
    /// The end of the users schedule, in replay ms.
    horizon_ms: Option<f64>,
    log: Option<BufWriter<File>>,
    /// Requests to send again, by send time in replay ms.
    waiting: BTreeMap<(SendAt, Uuid), PendingRequest>,
    attempts: FxHashMap<Uuid, u32>,
    given_up: Vec<Uuid>,
}

/// A send time as a map key. Replay times are finite and not negative, so their bits order as
/// the values do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SendAt(u64);

impl SendAt {
    fn new(at_ms: f64) -> Self {
        Self(at_ms.max(0.0).to_bits())
    }

    fn ms(self) -> f64 {
        f64::from_bits(self.0)
    }
}

impl ReplayClients {
    /// `users` is the schedule the run plays, and `log` a file for one JSON line per offer,
    /// refusal and retry.
    pub(super) fn new(users: Option<&Path>, log: Option<&Path>) -> Result<Self> {
        let log = log
            .map(|path| {
                File::create(path)
                    .map(BufWriter::new)
                    .with_context(|| format!("creating the refusal log {}", path.display()))
            })
            .transpose()?;
        Ok(Self {
            horizon_ms: users.map(horizon_ms).transpose()?,
            log,
            ..Self::default()
        })
    }

    /// The request is about to reach the router: its first offer, or a retry.
    pub(super) fn sends(&mut self, request: &PendingRequest, now_ms: f64) -> Result<()> {
        let kind = if self.attempts.contains_key(&request.uuid) {
            "retry"
        } else {
            "offer"
        };
        self.write(kind, None, request, now_ms)
    }

    /// The router refused the request at `now_ms`.
    pub(super) fn refused(
        &mut self,
        request: PendingRequest,
        refusal: Refusal,
        now_ms: f64,
    ) -> Result<()> {
        let reason = match refusal {
            Refusal::Classify => "classify",
            Refusal::Expired => "expired",
        };
        self.write("refused", Some(reason), &request, now_ms)?;
        let attempt = self.attempts.entry(request.uuid).or_insert(0);
        let at_ms = now_ms + retry_delay_ms(*attempt);
        *attempt += 1;
        if self.horizon_ms.is_some_and(|horizon| at_ms < horizon) {
            self.waiting
                .insert((SendAt::new(at_ms), request.uuid), request);
        } else {
            self.attempts.remove(&request.uuid);
            self.given_up.push(request.uuid);
        }
        Ok(())
    }

    /// The requests that are sent again by `now_ms`, in send order.
    pub(super) fn take_due(&mut self, now_ms: f64) -> VecDeque<PendingRequest> {
        let mut due = VecDeque::new();
        while let Some(entry) = self.waiting.first_entry()
            && entry.key().0.ms() <= now_ms
        {
            due.push_back(entry.remove());
        }
        due
    }

    pub(super) fn next_send_ms(&self) -> Option<f64> {
        self.waiting.keys().next().map(|(at, _)| at.ms())
    }

    pub(super) fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// The request ended: its sender forgets it.
    pub(super) fn forget(&mut self, uuid: Uuid) {
        if self.attempts.remove(&uuid).is_some() {
            self.waiting.retain(|(_, waiting), _| *waiting != uuid);
        }
    }

    /// The requests whose sender gave up since the last call.
    pub(super) fn take_given_up(&mut self) -> Vec<Uuid> {
        std::mem::take(&mut self.given_up)
    }

    fn write(
        &mut self,
        kind: &str,
        reason: Option<&str>,
        request: &PendingRequest,
        now_ms: f64,
    ) -> Result<()> {
        let Some(log) = &mut self.log else {
            return Ok(());
        };
        let line = serde_json::json!({
            "t": now_ms / 1000.0,
            "kind": kind,
            "reason": reason,
            "uuid": request.request_id(),
            "class": request.policy_class(),
            "session": request.session_id.as_deref(),
        });
        writeln!(log, "{line}").context("writing the refusal log")
    }
}

/// The wait before a request refused for the `attempt`-th time, from 0, is sent again.
fn retry_delay_ms(attempt: u32) -> f64 {
    f64::from(2000_u32 << attempt.min(4)).min(30_000.0)
}

/// `horizon_s` of the users schedule at `path`, in ms.
fn horizon_ms(path: &Path) -> Result<f64> {
    #[derive(Deserialize)]
    struct Schedule {
        horizon_s: f64,
    }
    let file =
        File::open(path).with_context(|| format!("reading users schedule {}", path.display()))?;
    let schedule: Schedule = serde_json::from_reader(std::io::BufReader::new(file))
        .with_context(|| format!("users schedule {} has no horizon_s", path.display()))?;
    Ok(schedule.horizon_s * 1000.0)
}
