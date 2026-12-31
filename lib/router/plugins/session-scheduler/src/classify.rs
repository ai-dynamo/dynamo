// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Classify: what each request is and how the router queues it.
//!
//! - **Who**: tenant, tier and class from the gateway ([`crate::inputs::Identity`]). The plugin
//!   trusts the (tier, class) pair and never downgrades it; a missing or unknown tier is the
//!   configured `default_tier`, a missing class is the request's policy class, else
//!   `default_class`. A request with no tenant is its own tenant (its session id), so one
//!   anonymous client cannot take a whole tier's share.
//! - **Session key** = session id and tenant ([`session_key`]): a client picks its ids, so an id
//!   names a session of its own tenant only, and so does a parent id.
//! - **Lane key** = session key: the gate holds sessions, so a held session blocks only itself.
//! - **No session id** (should not happen; a client without session headers):
//!   the request is a one-request session of its own, [`sessionless_id`], in its tier and
//!   class. It goes through the gate like any other and ends when its request does. The
//!   `sessionless` counter and the seat log's `sessionless` field mark these sessions so a
//!   scorer can leave them out or count them; the plugin's own family views leave
//!   them out.
//! - **Due time**: a turn waiting for a seat is due at its arrival plus its tier's wait limit;
//!   the router refuses it then with a plain 429 (the gate never refuses). A turn of a seated
//!   or parked session has no due time: seated turns go, a parked session resumes and is never
//!   refused.
//! - **Cost**: the router's default (input tokens less cached).
//! - **Clock**: a turn's attainment clock starts at its first offer; a retry after a refusal
//!   inherits the refused turn's first offer, by session. When the client sends a
//!   stable turn id (`x-dynamo-turn-id`) on both, the retry must name the refused turn:
//!   a request naming another turn is the session's next turn, with its own clock and wait.

use std::time::Duration;

use tokio::time::Instant;

use crate::config::SessionSchedulerConfig;
use crate::inputs::RequestIdentity;

/// Tenant, tier and class the scheduler uses for a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Who {
    pub tenant: String,
    pub tier: String,
    pub class: String,
}

/// The prefix of a sessionless request's session id.
pub const SESSIONLESS_PREFIX: &str = "sessionless:";

/// The one-request session of a request with no session id: its request id behind
/// [`SESSIONLESS_PREFIX`].
pub fn sessionless_id(request_id: &str) -> String {
    format!("{SESSIONLESS_PREFIX}{request_id}")
}

/// Between a session id and its tenant in a [`session_key`]. No tenant has one: it is a header's
/// value, which holds no control character.
const KEY_SEPARATOR: char = '\u{1f}';

/// The key of a session in every table, record and lane of the scheduler: its id, and the tenant
/// that sends it. A client picks its ids, so two tenants may use the same one, and neither may
/// reach the other's session by it. [`session_id`] is the id alone, for logs.
pub fn session_key(tenant: Option<&str>, id: &str) -> String {
    match tenant {
        None if !id.contains(KEY_SEPARATOR) => id.to_owned(),
        tenant => format!("{id}{KEY_SEPARATOR}{}", tenant.unwrap_or_default()),
    }
}

/// The id the client sent, from its session's key.
pub fn session_id(key: &str) -> &str {
    key.rsplit_once(KEY_SEPARATOR).map_or(key, |(id, _)| id)
}

/// Resolve who a request is from what the gateway sent and the request's policy class.
pub fn resolve(
    config: &SessionSchedulerConfig,
    identity: RequestIdentity,
    policy_class: Option<&str>,
    session_id: &str,
) -> Who {
    let tier = identity
        .tier
        .filter(|t| config.tier(t).is_some())
        .unwrap_or_else(|| config.admission.identity.default_tier.clone());
    let class = identity
        .class
        .or_else(|| policy_class.map(str::to_owned))
        .unwrap_or_else(|| config.default_class.clone());
    let tenant = identity.tenant.unwrap_or_else(|| session_id.to_owned());
    Who {
        tenant,
        tier,
        class,
    }
}

/// When a turn waiting for a seat is refused: its arrival plus its tier's wait limit.
pub fn due_at(config: &SessionSchedulerConfig, tier: &str, arrived: Instant) -> Instant {
    arrived + config.wait_limit(tier)
}

/// A turn the wait limit refused, kept on its session for the client's retry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefusedTurn {
    /// Its first offer (itself inherited, when it was a retry).
    pub first_offer: Instant,
    /// When the refused attempt arrived: the session's place is held, and its retry inherits
    /// the first offer, for the retry window from here.
    pub attempt: Instant,
    /// Its stable turn id from the client, when it sent one.
    pub turn_id: Option<String>,
}

impl RefusedTurn {
    /// Whether a request with `turn_id` is another turn than this refused one: both carry a
    /// stable turn id and they differ. Without an id on either side the request is taken
    /// to be the retry, as a session has one turn outstanding at a time.
    pub fn is_other_turn(&self, turn_id: Option<&str>) -> bool {
        matches!((self.turn_id.as_deref(), turn_id), (Some(a), Some(b)) if a != b)
    }
}

/// A turn's first offer: the refused turn's, when this turn retries it within the window from
/// the refused attempt (the same anchor that ends an away session's place), else its own
/// ingress. A turn refused more than once keeps the first offer of its first attempt.
pub fn first_offer(
    refused: Option<&RefusedTurn>,
    ingress: Instant,
    retry_window: Duration,
    turn_id: Option<&str>,
) -> Instant {
    match refused {
        Some(r)
            if ingress.saturating_duration_since(r.attempt) <= retry_window
                && !r.is_other_turn(turn_id) =>
        {
            r.first_offer
        }
        _ => ingress,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::m1;

    #[test]
    fn the_gateway_pair_is_trusted_and_gaps_fall_back() {
        let c = m1();
        let who = resolve(
            &c,
            RequestIdentity {
                tenant: Some("acme".into()),
                tier: Some("gold".into()),
                class: Some("standard".into()),
            },
            Some("best_effort"),
            "s1",
        );
        assert_eq!(
            who,
            Who {
                tenant: "acme".into(),
                tier: "gold".into(),
                class: "standard".into()
            }
        );
        let who = resolve(
            &c,
            RequestIdentity {
                tier: Some("platinum".into()),
                ..Default::default()
            },
            Some("best_effort"),
            "s1",
        );
        assert_eq!(who.tier, "bronze", "unknown tier: the default tier");
        assert_eq!(
            who.class, "best_effort",
            "no class header: the policy class"
        );
        assert_eq!(who.tenant, "s1", "no tenant: its own tenant");
        let who = resolve(&c, RequestIdentity::default(), None, "s1");
        assert_eq!(who.class, "standard");
    }

    #[test]
    fn due_time_is_arrival_plus_the_tiers_wait_limit() {
        let c = m1();
        let t0 = Instant::now();
        assert_eq!(due_at(&c, "gold", t0), t0 + Duration::from_secs(600));
        assert_eq!(due_at(&c, "bronze", t0), t0 + Duration::from_secs(3600));
    }

    #[test]
    fn a_retry_inherits_the_refused_turns_first_offer_within_the_window() {
        let t0 = Instant::now();
        let w = Duration::from_secs(1200);
        let once = RefusedTurn {
            first_offer: t0,
            attempt: t0,
            turn_id: None,
        };
        let retry = t0 + Duration::from_secs(700);
        assert_eq!(first_offer(Some(&once), retry, w, None), t0);
        assert_eq!(first_offer(None, retry, w, None), retry);
        let much_later = t0 + Duration::from_secs(5000);
        assert_eq!(first_offer(Some(&once), much_later, w, None), much_later);
        // Refused again on the retry at 700: the window runs from that attempt.
        let twice = RefusedTurn {
            first_offer: t0,
            attempt: retry,
            turn_id: None,
        };
        let second_retry = t0 + Duration::from_secs(1310);
        assert_eq!(first_offer(Some(&twice), second_retry, w, None), t0);
        assert_eq!(
            first_offer(Some(&once), second_retry, w, None),
            second_retry
        );
    }

    /// With a stable turn id on both, only the refused turn's own retry inherits its first
    /// offer; another turn of the session starts its own clock. Without an id on either side
    /// the session-keyed rule stands.
    #[test]
    fn a_turn_id_tells_the_retry_from_the_sessions_next_turn() {
        let t0 = Instant::now();
        let w = Duration::from_secs(1200);
        let refused = RefusedTurn {
            first_offer: t0,
            attempt: t0,
            turn_id: Some("s:3".into()),
        };
        let retry = t0 + Duration::from_secs(30);
        assert_eq!(first_offer(Some(&refused), retry, w, Some("s:3")), t0);
        assert_eq!(first_offer(Some(&refused), retry, w, Some("s:4")), retry);
        assert_eq!(first_offer(Some(&refused), retry, w, None), t0);
        let unnamed = RefusedTurn {
            turn_id: None,
            ..refused.clone()
        };
        assert_eq!(first_offer(Some(&unnamed), retry, w, Some("s:4")), t0);
        assert!(refused.is_other_turn(Some("s:4")));
        assert!(!refused.is_other_turn(Some("s:3")) && !refused.is_other_turn(None));
    }
}
