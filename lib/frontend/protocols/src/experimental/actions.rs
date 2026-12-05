// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot action-policy sessions: one bidirectional stream per client connection, whose
//! frames the frontend relays unchanged between the client and the engine serving it.

use bytes::Bytes;
use dynamo_error::{Annotated, DynamoError, ErrorType, MaybeError};
use serde::{Deserialize, Serialize};

/// What one [`ActionFrame`] carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActionFrameKind {
    /// A binary message; `data` is its payload, opaque to the frontend.
    Binary,
    /// A text message; `data` is its UTF-8 payload.
    Text,
    /// Either peer closed the session. The relay forwards the optional close code
    /// and reason to the other peer.
    Close,
}

/// One message of an action-policy session, relayed unchanged between the client
/// and the engine that owns the session's protocol state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionFrame {
    pub kind: ActionFrameKind,
    #[serde(default)]
    pub data: Bytes,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ActionFrame {
    pub fn binary(data: impl Into<Bytes>) -> Self {
        Self {
            kind: ActionFrameKind::Binary,
            data: data.into(),
            code: None,
            reason: None,
        }
    }

    /// `data` is taken as it is, so a relay hands over a WebSocket text payload without
    /// copying it. The peer that turns the frame back into a text message checks the UTF-8.
    pub fn text(data: impl Into<Bytes>) -> Self {
        Self {
            kind: ActionFrameKind::Text,
            data: data.into(),
            code: None,
            reason: None,
        }
    }

    /// A close, with the close code and reason the peer gave, if any.
    pub fn close(code: Option<u16>, reason: Option<String>) -> Self {
        Self {
            kind: ActionFrameKind::Close,
            data: Bytes::new(),
            code,
            reason,
        }
    }
}

/// A frame the engine sends back. A close that carries a WebSocket error code also reports
/// a typed error, so telemetry sees a policy failure without the frontend decoding `data`.
///
/// One code changes routing as well. `1012` (service restart) says the policy server is
/// going away, not only this session: it maps to `WorkerUnavailable`, on which the router
/// stops sending new sessions to that engine for its inhibition period, as for any worker
/// it finds down. Every other code, `1013` (try again later) included, describes its own
/// session and leaves the engine routable.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ActionResponse(pub Annotated<ActionFrame>);

impl ActionResponse {
    pub fn from_data(frame: ActionFrame) -> Self {
        Self(Annotated::from_data(frame))
    }
}

impl MaybeError for ActionResponse {
    fn from_err(error: impl std::error::Error + 'static) -> Self {
        Self(Annotated::from_err(error))
    }

    fn err(&self) -> Option<DynamoError> {
        if let Some(error) = self.0.err() {
            return Some(error);
        }
        let frame = self.0.data.as_ref()?;
        if frame.kind != ActionFrameKind::Close {
            return None;
        }
        let kind = match frame.code? {
            1002 | 1003 | 1007 | 1008 => ErrorType::InvalidRequest,
            1009 => ErrorType::PayloadTooLarge,
            1010 | 1014 => ErrorType::BackendProtocol,
            1011 => ErrorType::Internal,
            1012 => ErrorType::WorkerUnavailable,
            1013 => ErrorType::WorkerOverloaded,
            // Normal and application-defined codes carry no portable error semantics.
            _ => return None,
        };
        Some(
            DynamoError::builder()
                .error_type(kind)
                .message("action policy closed the session")
                .build(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_code_reports_policy_error_without_changing_the_wire() {
        for (code, expected) in [
            (1000, None),
            (1001, None),
            (1002, Some(ErrorType::InvalidRequest)),
            (1003, Some(ErrorType::InvalidRequest)),
            (1007, Some(ErrorType::InvalidRequest)),
            (1008, Some(ErrorType::InvalidRequest)),
            (1009, Some(ErrorType::PayloadTooLarge)),
            (1010, Some(ErrorType::BackendProtocol)),
            (1011, Some(ErrorType::Internal)),
            (1012, Some(ErrorType::WorkerUnavailable)),
            (1013, Some(ErrorType::WorkerOverloaded)),
            (1014, Some(ErrorType::BackendProtocol)),
            (4001, None),
        ] {
            let worker = Annotated::from_data(ActionFrame::close(
                Some(code),
                Some("policy response".to_string()),
            ));
            assert!(worker.err().is_none());
            let plain = rmp_serde::to_vec_named(&worker).unwrap();
            let response: ActionResponse = rmp_serde::from_slice(&plain).unwrap();
            assert_eq!(response.err().map(|error| error.error_type()), expected);
            assert_eq!(rmp_serde::to_vec_named(&response).unwrap(), plain);
        }
    }

    #[test]
    fn typed_errors_win_and_binary_payloads_stay_opaque() {
        // Only a close reports an error: the fields are public, so a data frame can
        // carry a code, and its payload stays opaque.
        let mut frame = ActionFrame::binary(Bytes::from_static(&[0xc1, 0xff]));
        frame.code = Some(1011);
        assert!(ActionResponse::from_data(frame).err().is_none());

        let original = DynamoError::builder()
            .error_type(ErrorType::Disconnected)
            .message("transport")
            .build();
        let mut annotated = Annotated::from_err(original);
        annotated.data = Some(ActionFrame::close(Some(1011), None));
        assert_eq!(
            ActionResponse(annotated).err().unwrap().error_type(),
            ErrorType::Disconnected
        );
    }
}
