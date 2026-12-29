// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Requests the router refuses for lack of capacity, and what the client gets for each.
//!
//! The statuses and the order of the checks are the Frontend's (`ErrorMessage::from_anyhow` in
//! `dynamo-llm`), so a client sees one contract with or without a gateway in front of the router.

use std::fmt::Display;

use axum::http::StatusCode;
use dynamo_admission::host::QueueRejection;
use dynamo_error::http::{SanitizedError, find_canonical_error_in_chain};
use dynamo_error::{ErrorClass, REQUEST_DEADLINE_EXCEEDED_MESSAGE, queue_deadline_error};
use dynamo_scheduler::host::{KvSchedulerError, SelectionError};

use crate::metrics;
use crate::picker::PickError;

/// Why the router refused a request. The message is the response body, so it carries no router
/// internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RouterRejection {
    /// No eligible worker has capacity for the request.
    #[error("{}", SanitizedError::Overloaded)]
    Overloaded,
    /// The request's policy class is at a queue limit. Workers may still have capacity.
    #[error("router queue is full")]
    QueueRejected,
    /// The request's deadline passed while it waited in the router's queue.
    #[error("{}", REQUEST_DEADLINE_EXCEEDED_MESSAGE)]
    DeadlineExceeded,
}

impl RouterRejection {
    pub(crate) const ALL: [Self; 3] = [
        Self::Overloaded,
        Self::QueueRejected,
        Self::DeadlineExceeded,
    ];

    /// The `reason` label of `dynamo_epp_router_rejections_total`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Overloaded => "overloaded",
            Self::QueueRejected => "queue_rejected",
            Self::DeadlineExceeded => "deadline_exceeded",
        }
    }

    /// The client's status: the configured overload status (529 by default) for a request
    /// dropped for lack of capacity, 429 for an expired deadline.
    pub fn status(self) -> StatusCode {
        match self {
            Self::Overloaded | Self::QueueRejected => SanitizedError::Overloaded.status(),
            Self::DeadlineExceeded => StatusCode::TOO_MANY_REQUESTS,
        }
    }

    /// The refusal behind an error from the embedded router, or `None` for any other failure.
    pub fn from_router_error(error: &anyhow::Error) -> Option<Self> {
        if error.chain().any(|cause| cause.is::<QueueRejection>()) {
            return Some(Self::QueueRejected);
        }
        if queue_deadline_error(error.as_ref()).is_some() {
            return Some(Self::DeadlineExceeded);
        }
        let error = find_canonical_error_in_chain(error.as_ref())?;
        (error.class() == ErrorClass::CapacityExhausted).then_some(Self::Overloaded)
    }

    /// The refusal behind an error from the standalone selection service, or `None` for any
    /// other failure. The service reports every refusal as 429.
    pub fn from_selection_error(error: &SelectionError) -> Option<Self> {
        match error {
            SelectionError::Scheduler(KvSchedulerError::DeadlineExceeded) => {
                Some(Self::DeadlineExceeded)
            }
            SelectionError::Scheduler(KvSchedulerError::QueueRejected(_)) => {
                Some(Self::QueueRejected)
            }
            _ => (error.status() == StatusCode::TOO_MANY_REQUESTS).then_some(Self::Overloaded),
        }
    }

    /// Counts the refusal, logs the router's own text for it, and returns the pick error.
    pub(crate) fn into_pick_error(self, cause: &dyn Display, request_id: &str) -> PickError {
        metrics::inc_router_rejection(self);
        tracing::debug!(
            request_id,
            reason = self.as_str(),
            error = %format_args!("{cause:#}"),
            "Router refused the request"
        );
        PickError::Rejected(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_admission::host::QueueLimitKind;
    use dynamo_error::{DynamoError, ErrorReason};

    fn queue_rejection() -> QueueRejection {
        QueueRejection {
            policy_class: "batch".to_string(),
            limit_kind: QueueLimitKind::Requests,
            current: 8,
            limit: 8,
        }
    }

    fn error_of(class: ErrorClass) -> DynamoError {
        DynamoError::builder()
            .error_type(class)
            .message("router detail")
            .build()
    }

    /// The Frontend's cases, in its order. Context added on the way up must not hide a refusal.
    #[test]
    fn router_errors_classify_as_the_frontend_does() {
        let queue_deadline = DynamoError::builder()
            .error_type(ErrorClass::DeadlineExceeded)
            .reason(ErrorReason::new("router.queue_deadline_exceeded").unwrap())
            .message("router detail")
            .build();
        let bad_request_from_overload = DynamoError::builder()
            .error_type(ErrorClass::InvalidArgument)
            .message("router detail")
            .cause(error_of(ErrorClass::ResourceExhausted))
            .build();

        let cases: Vec<(anyhow::Error, Option<RouterRejection>)> = vec![
            (
                queue_rejection().into(),
                Some(RouterRejection::QueueRejected),
            ),
            (
                queue_deadline.into(),
                Some(RouterRejection::DeadlineExceeded),
            ),
            // One overloaded worker, then a whole pool without capacity.
            (
                error_of(ErrorClass::WorkerOverloaded).into(),
                Some(RouterRejection::Overloaded),
            ),
            (
                error_of(ErrorClass::ResourceExhausted).into(),
                Some(RouterRejection::Overloaded),
            ),
            // A transport timeout has the deadline's class but is not the queue's.
            (error_of(ErrorClass::DeadlineExceeded).into(), None),
            (error_of(ErrorClass::Unavailable).into(), None),
            (bad_request_from_overload.into(), None),
            (anyhow::anyhow!("all eligible workers are overloaded"), None),
        ];
        for (error, expected) in cases {
            let label = format!("{error:?}");
            assert_eq!(
                RouterRejection::from_router_error(&error),
                expected,
                "{label}"
            );
            assert_eq!(
                RouterRejection::from_router_error(&error.context("decode selection failed")),
                expected,
                "with context: {label}"
            );
        }
    }

    #[test]
    fn selection_errors_classify_like_router_errors() {
        for (error, expected) in [
            (
                KvSchedulerError::QueueRejected(queue_rejection()),
                Some(RouterRejection::QueueRejected),
            ),
            (
                KvSchedulerError::DeadlineExceeded,
                Some(RouterRejection::DeadlineExceeded),
            ),
            (
                KvSchedulerError::AllEligibleWorkersOverloaded,
                Some(RouterRejection::Overloaded),
            ),
            (
                KvSchedulerError::PinnedWorkerOverloaded { worker_id: 7 },
                Some(RouterRejection::Overloaded),
            ),
            (KvSchedulerError::NoEndpoints, None),
            (KvSchedulerError::AllEligibleWorkersFiltered, None),
        ] {
            let error = SelectionError::Scheduler(error);
            assert_eq!(
                RouterRejection::from_selection_error(&error),
                expected,
                "{error:?}"
            );
        }
    }
}
