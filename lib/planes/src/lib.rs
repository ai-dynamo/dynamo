// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire protocols, event delivery and stream framing shared by distributed endpoints.

pub mod codec;
pub mod event_plane;
pub mod request;
pub mod response;
pub mod transport_metrics;

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use dynamo_error::{DynamoError, ErrorType};
use dynamo_transports::config::env_config::{DEFAULT_MAX_MESSAGE_SIZE, max_request_size};
#[cfg(test)]
use dynamo_transports::test_utils;
pub use response::tcp::StreamSender;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::OnceLock;

/// Keep sends within the limit of older workers during rolling upgrades.
pub const DEFAULT_TCP_MAX_MESSAGE_SIZE: usize = 32 * 1024 * 1024;

/// TCP workers send this prefix when an endpoint has no handler or the worker pool
/// channel is closed. The frontend maps these replies to `WorkerUnavailable` by
/// default. Older Dynamo clients rely on this prefix to recognize the rejection.
pub const ACK_UNAVAILABLE_PREFIX: &str = "Server unavailable:";

/// Prefix a request-plane server writes on the request connection when a request frame
/// exceeds its `DYN_TCP_MAX_MESSAGE_SIZE`. Current clients must match it before the
/// generic `Server overloaded:` prefix and must not retry it on another worker. Older
/// clients recognize only that generic prefix, so they treat the reply as an overload
/// instead of a successful ACK and do not wait for a response stream.
pub const ACK_REQUEST_TOO_LARGE_PREFIX: &str = "Server overloaded: request too large:";

dynamo_transports::env_config! {
    /// Accept larger requests before raising the default send limit.
    fn tcp_receive_limit() -> usize =
        dynamo_env_names::request_plane::DYN_TCP_MAX_MESSAGE_SIZE,
        default = max_request_size()
            .map_or(DEFAULT_MAX_MESSAGE_SIZE, std::num::NonZeroUsize::get);
}

static REQUEST_PLANE_PAYLOAD_CODEC: OnceLock<RequestPlanePayloadCodec> = OnceLock::new();
dynamo_transports::env_config! {
    /// Maximum request frame sent by the TCP client.
    pub fn get_tcp_max_message_size() -> usize =
        dynamo_env_names::request_plane::DYN_TCP_MAX_MESSAGE_SIZE,
        default = max_request_size()
            .map_or(DEFAULT_TCP_MAX_MESSAGE_SIZE, std::num::NonZeroUsize::get);
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RequestPlanePayloadCodec {
    /// The serde default deliberately remains JSON for wire compatibility with
    /// control messages produced before the payload codec field existed.
    #[default]
    Json,
    Msgpack,
}

impl RequestPlanePayloadCodec {
    pub fn configured() -> Self {
        *REQUEST_PLANE_PAYLOAD_CODEC.get_or_init(Self::from_env)
    }

    fn from_env() -> Self {
        let value = std::env::var(dynamo_env_names::request_plane::DYN_REQUEST_PLANE_CODEC).ok();
        Self::from_config_value(value.as_deref())
    }

    pub fn from_config_value(value: Option<&str>) -> Self {
        match value {
            None | Some("") | Some("msgpack") => Self::Msgpack,
            Some("json") => Self::Json,
            Some(other) => {
                tracing::warn!(
                    env_var = dynamo_env_names::request_plane::DYN_REQUEST_PLANE_CODEC,
                    value = other,
                    "invalid request plane payload codec, defaulting to msgpack"
                );
                Self::Msgpack
            }
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Msgpack => "msgpack",
        }
    }

    pub fn encode<T: Serialize>(&self, value: &T) -> Result<Vec<u8>> {
        match self {
            Self::Json => Ok(serde_json::to_vec(value)?),
            Self::Msgpack => Ok(rmp_serde::to_vec_named(value)?),
        }
    }

    /// Encode into a caller-owned writer, so a hot path can reuse one buffer
    /// across frames instead of allocating per frame.
    ///
    /// Emits the same bytes as [`Self::encode`], which
    /// `encode_into_matches_encode_byte_for_byte` pins for both codecs.
    pub fn encode_into<T, W>(&self, value: &T, writer: &mut W) -> Result<()>
    where
        T: Serialize + ?Sized,
        W: std::io::Write,
    {
        match self {
            Self::Json => Ok(serde_json::to_writer(writer, value)?),
            Self::Msgpack => Ok(rmp_serde::encode::write_named(writer, value)?),
        }
    }

    pub fn decode<T: DeserializeOwned>(&self, bytes: &[u8]) -> Result<T> {
        match self {
            Self::Json => Ok(serde_json::from_slice(bytes)?),
            Self::Msgpack => Ok(rmp_serde::from_slice(bytes)?),
        }
    }
}

/// Starting capacity for a buffer that one response frame is encoded into.
///
/// Matches `serde_json::to_vec`'s own default so msgpack — which otherwise
/// starts at zero — stops regrowing its buffer on every streamed frame.
pub const RESPONSE_ENCODE_CAPACITY_HINT: usize = 128;

/// `WorkQueueConsumer` is a generic interface for a work queue that can be used to send and receive
#[async_trait]
pub trait WorkQueueConsumer {
    async fn dequeue(&self) -> Result<Bytes, String>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum StreamType {
    Request,
    Response,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestType {
    SingleIn,
    ManyIn,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseType {
    SingleOut,
    ManyOut,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestControlMessage {
    pub id: String,
    pub request_type: RequestType,
    pub response_type: ResponseType,
    #[serde(default)]
    pub payload_codec: RequestPlanePayloadCodec,
    pub connection_info: ConnectionInfo,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub metadata: std::collections::BTreeMap<String, String>,
    /// Wall-clock send timestamp (nanos since UNIX epoch) for transport latency breakdown.
    /// Uses `SystemTime` so accuracy depends on NTP sync between frontend and backend hosts.
    /// Reliable for single-machine profiling; treat cross-host values as approximate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frontend_send_ts_ns: Option<u64>,
    /// For bidirectional dispatch (`request_type == ManyIn`): connection info the
    /// worker dials back to in order to receive subsequent request frames. `None`
    /// for the unary path, which is the wire-compatible default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_stream_connection_info: Option<ConnectionInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ControlMessage {
    Stop,
    Kill,
    Sentinel,
}

/// This is the first message in a `ResponseStream`. This is not a message that gets process
/// by the general pipeline, but is a control message that is awaited before the
/// `AsyncEngine::generate` method is allowed to return.
///
/// If an error is present, the `AsyncEngine::generate` method will return the error instead
/// of returning the `ResponseStream`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ResponseStreamPrologue {
    pub error: Option<String>,

    /// The same failure as `error`, but keeping the worker's
    /// [`dynamo_error::ErrorType`] instead of only its display text, so the
    /// frontend can classify a
    /// pre-stream failure (for example, a backend refusing a request it can
    /// never serve) rather than guessing from a message.
    ///
    /// `Option` plus `#[serde(default)]` is a compatibility requirement, not a
    /// convenience: worker and frontend are deployed independently, so during a
    /// rolling upgrade an old worker sends a prologue without this field and a
    /// new worker sends one an old frontend does not know. A required field
    /// would break the handshake in both directions; an absent field or unrecognized legacy
    /// `error_type` decodes to `None` and the frontend falls back to the untyped behavior.
    /// A payload with the semantic `class` field uses `DynamoError`'s fail-closed policy.
    #[serde(
        default,
        deserialize_with = "deserialize_typed_error",
        skip_serializing_if = "Option::is_none"
    )]
    pub typed_error: Option<DynamoError>,
}

fn deserialize_typed_error<'de, D>(deserializer: D) -> Result<Option<DynamoError>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let typed_error = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(typed_error.and_then(|typed_error| {
        // The legacy enum decoder rejected future variants. ErrorClass is tolerant, so
        // compare the raw value with its canonical round trip to preserve that fallback.
        if typed_error.get("class").is_none()
            && let Some(wire_error_type) = typed_error.get("error_type")
        {
            let round_trip = serde_json::from_value::<ErrorType>(wire_error_type.clone())
                .ok()
                .and_then(|error_type| serde_json::to_value(error_type).ok());
            if round_trip.as_ref() != Some(wire_error_type) {
                return None;
            }
        }
        serde_json::from_value(typed_error).ok()
    }))
}

/// A pre-stream failure as it reaches the requesting side of the transport.
///
/// `message` is the display text the prologue has always carried.
/// `typed_error` is the worker's own [`DynamoError`] when the worker was new
/// enough to send one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamPrologueError {
    pub message: String,
    pub typed_error: Option<DynamoError>,
}

impl StreamPrologueError {
    /// A failure detected by the transport itself, with no worker error behind it.
    pub fn from_message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            typed_error: None,
        }
    }

    /// A worker failure, keeping the display text the prologue has always
    /// carried alongside the worker's typed error.
    pub fn new(message: impl Into<String>, typed_error: DynamoError) -> Self {
        Self {
            message: message.into(),
            typed_error: Some(typed_error),
        }
    }
}

impl std::fmt::Display for StreamPrologueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// Derefs to the message so code written against the previous `String` error
/// keeps working: `err.contains(..)`, `err.len()`, `&err[..]` all still resolve.
/// Only an explicit `String` type annotation or signature needs updating.
impl std::ops::Deref for StreamPrologueError {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.message
    }
}

impl AsRef<str> for StreamPrologueError {
    fn as_ref(&self) -> &str {
        &self.message
    }
}

impl From<String> for StreamPrologueError {
    fn from(message: String) -> Self {
        Self::from_message(message)
    }
}

impl From<&str> for StreamPrologueError {
    fn from(message: &str) -> Self {
        Self::from_message(message)
    }
}

/// Connection Info is encoded as JSON and then again serialized has part of the Transport
/// Layer. The double serialization is not performance critical as it is only done once per
/// connection. The primary reason storing the ConnecitonInfo has a JSON string is for type
/// erasure. The Transport Layer will check the [`ConnectionInfo::transport`] type and then
/// route it to the appropriate instance of the Transport, which will then deserialize the
/// [`ConnectionInfo::info`] field to its internal connection info object.
///
/// Optionally, this object could become strongly typed for which all possible combinations
/// of transport and connection info would need to be enumerated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConnectionInfo {
    pub transport: String,
    pub info: String,
}

/// Default number of frames buffered between the data-plane socket task and the
/// engine consumer/producer for a single stream. Preserves the historically
/// hard-coded mpsc channel capacity used by the TCP transport.
pub const DEFAULT_SEND_BUFFER_COUNT: usize = 64;

/// Unique identifier for an endpoint instance
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EndpointInstanceId {
    pub namespace: String,
    pub component: String,
    pub endpoint: String,
    pub instance_id: u64,
}

impl EndpointInstanceId {
    /// Converts to a path string.
    pub fn to_path(&self) -> String {
        format!(
            "{}/{}/{}/{:x}",
            self.namespace, self.component, self.endpoint, self.instance_id
        )
    }

    /// Parses an endpoint instance path.
    pub fn from_path(path: &str) -> Result<Self> {
        let parts: Vec<&str> = path.split('/').collect();
        if parts.len() != 4 {
            anyhow::bail!(
                "Invalid EndpointInstanceId path: expected 4 parts, got {}",
                parts.len()
            );
        }
        Ok(Self {
            namespace: parts[0].to_string(),
            component: parts[1].to_string(),
            endpoint: parts[2].to_string(),
            instance_id: u64::from_str_radix(parts[3], 16)
                .map_err(|e| anyhow::anyhow!("Invalid instance_id hex: {}", e))?,
        })
    }
}

#[cfg(test)]
#[tokio::test]
async fn request_size_precedence() {
    use dynamo_env_names::{
        llm::DYN_HTTP_BODY_LIMIT_MB,
        request_plane::{DYN_MAX_REQUEST_SIZE_MB, DYN_TCP_MAX_MESSAGE_SIZE},
    };
    use dynamo_transports::config::env_config::http_body_limit_with_setting;
    const MIB: usize = 1024 * 1024;
    // The TCP getter caches its value for the lifetime of the process.
    if let Ok(expected) = std::env::var("TEST_EXPECTED_TCP_LIMIT") {
        assert_eq!(
            get_tcp_max_message_size(),
            expected.parse::<usize>().unwrap()
        );
        let receive_limit = std::env::var("TEST_EXPECTED_RECEIVE_LIMIT")
            .unwrap()
            .parse::<u32>()
            .unwrap();
        // Declare a frame with empty endpoint and headers. At the limit the
        // decoder asks for the missing body, one byte over it rejects the header.
        for (size, expected) in [
            (receive_limit, std::io::ErrorKind::UnexpectedEof),
            (receive_limit + 1, std::io::ErrorKind::InvalidData),
        ] {
            let mut header = [0u8; 8];
            header[4..].copy_from_slice(&(size - 8).to_be_bytes());
            let mut decoder = codec::ZeroCopyTcpDecoder::new();
            let err = decoder
                .read_message(&mut header.as_slice())
                .await
                .unwrap_err();
            assert_eq!(err.kind(), expected);
        }
        let (bytes, setting) = http_body_limit_with_setting();
        assert_eq!(
            setting,
            std::env::var("TEST_EXPECTED_HTTP_SETTING").unwrap()
        );
        assert_eq!(
            bytes,
            std::env::var("TEST_EXPECTED_HTTP_LIMIT")
                .unwrap()
                .parse::<usize>()
                .unwrap()
        );
        return;
    }
    let http_key = DYN_HTTP_BODY_LIMIT_MB;
    let shared_key = DYN_MAX_REQUEST_SIZE_MB;
    for (shared, http, tcp, http_mb, setting, send_mb, receive_mb) in [
        (None, None, None, 64, http_key, 32, 64),
        (Some("128"), None, None, 128, shared_key, 128, 128),
        (Some("128"), Some("8"), None, 8, http_key, 128, 128),
        (Some("128"), None, Some("4194304"), 128, shared_key, 4, 4),
        (Some("32"), None, None, 32, shared_key, 32, 32),
        (Some("0"), None, None, 64, http_key, 32, 64),
        (
            Some("18446744073709551615"),
            None,
            None,
            64,
            http_key,
            32,
            64,
        ),
    ] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        for (key, value) in [
            (DYN_MAX_REQUEST_SIZE_MB, shared),
            (DYN_HTTP_BODY_LIMIT_MB, http),
            (DYN_TCP_MAX_MESSAGE_SIZE, tcp),
        ] {
            child.env_remove(key);
            if let Some(value) = value {
                child.env(key, value);
            }
        }
        assert!(
            child
                .args(["--exact", std::thread::current().name().unwrap()])
                .env("TEST_EXPECTED_TCP_LIMIT", (send_mb * MIB).to_string())
                .env(
                    "TEST_EXPECTED_RECEIVE_LIMIT",
                    (receive_mb * MIB).to_string()
                )
                .env("TEST_EXPECTED_HTTP_SETTING", setting)
                .env("TEST_EXPECTED_HTTP_LIMIT", (http_mb * MIB).to_string())
                .status()
                .unwrap()
                .success()
        );
    }
}
