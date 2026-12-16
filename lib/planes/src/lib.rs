// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire protocols, event delivery and stream registration shared by distributed endpoints.

pub mod codec;
pub mod event_plane;
pub mod request;
pub mod response;
pub mod tombstones;
pub mod transport_metrics;

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use dynamo_error::{DynamoError, ErrorType};
#[cfg(test)]
use dynamo_transports::test_utils;
pub use response::tcp::StreamSender;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
#[cfg(test)]
use std::sync::Arc;
use std::sync::OnceLock;

/// Shared default maximum TCP message size across request-plane components.
pub const DEFAULT_TCP_MAX_MESSAGE_SIZE: usize = 32 * 1024 * 1024;

/// Prefix a request-plane server writes on the request connection to reject a request it cannot
/// serve. The client matches on it to classify the reply as a rejection rather than the success
/// ACK; anything it does not recognise is read as the ACK and it waits for a response stream.
/// Both ends must use this constant.
pub const ACK_UNAVAILABLE_PREFIX: &str = "Server unavailable:";

static REQUEST_PLANE_PAYLOAD_CODEC: OnceLock<RequestPlanePayloadCodec> = OnceLock::new();
dynamo_transports::env_config! {
    /// Read the configured TCP max message size once and share it across client,
    /// server, and zero-copy decoder code paths.
    pub fn get_tcp_max_message_size() -> usize =
        dynamo_env_names::request_plane::DYN_TCP_MAX_MESSAGE_SIZE,
        default = DEFAULT_TCP_MAX_MESSAGE_SIZE;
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

/// Resolves once the worker's response stream is established, or with a
/// [`StreamPrologueError`] carrying both the failure's display text and, when
/// the worker sent one, its [`dynamo_error::ErrorType`], so the requesting side
/// can classify a pre-stream failure without parsing the message.
pub type StreamProvider<T> = tokio::sync::oneshot::Receiver<Result<T, StreamPrologueError>>;

/// Owning `Drop` here (rather than on `RegisteredStream`) lets `into_parts()`
/// move the public fields out by plain destructure.
struct Cleanup(Option<Box<dyn FnOnce() + Send + 'static>>);

impl Drop for Cleanup {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

/// Awaitable handle for a stream sender or receiver. Dropping the handle without
/// a successful `wait()` or a call to `into_parts()` runs the optional cleanup
/// closure, removing the registration from the stream server's maps.
pub struct RegisteredStream<T> {
    pub connection_info: ConnectionInfo,
    pub stream_provider: StreamProvider<T>,
    registration_id: Option<uuid::Uuid>,
    cleanup: Cleanup,
}

impl<T> std::fmt::Debug for RegisteredStream<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredStream")
            .field("connection_info", &self.connection_info)
            .finish_non_exhaustive()
    }
}

impl<T> RegisteredStream<T> {
    pub fn new(connection_info: ConnectionInfo, stream_provider: StreamProvider<T>) -> Self {
        Self {
            connection_info,
            stream_provider,
            registration_id: None,
            cleanup: Cleanup(None),
        }
    }

    pub fn with_registration_id(mut self, registration_id: uuid::Uuid) -> Self {
        self.registration_id = Some(registration_id);
        self
    }

    pub fn registration_id(&self) -> Option<uuid::Uuid> {
        self.registration_id
    }

    pub fn with_cleanup<F>(mut self, cleanup: F) -> Self
    where
        F: FnOnce() + Send + 'static,
    {
        self.cleanup.0 = Some(Box::new(cleanup));
        self
    }

    /// Consume the registration, disarming the RAII cleanup. Caller takes
    /// responsibility for cleanup if the stream provider is never awaited.
    pub fn into_parts(self) -> (ConnectionInfo, StreamProvider<T>) {
        let Self {
            connection_info,
            stream_provider,
            registration_id: _,
            mut cleanup,
        } = self;
        cleanup.0.take();
        (connection_info, stream_provider)
    }

    /// Await the stream provider, keeping registration cleanup armed until success.
    ///
    /// An error or a dropped future removes the registration from the transport.
    /// Once the stream is established, cleanup is disarmed and the transport owns
    /// the stream's remaining lifecycle.
    pub async fn wait(
        mut self,
    ) -> Result<Result<T, StreamPrologueError>, tokio::sync::oneshot::error::RecvError> {
        let result = (&mut self.stream_provider).await;
        if matches!(result, Ok(Ok(_))) {
            self.cleanup.0.take();
        }
        result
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
mod registered_stream_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn dummy_conn_info() -> ConnectionInfo {
        ConnectionInfo {
            transport: "test".to_string(),
            info: "{}".to_string(),
        }
    }

    /// Drop without `into_parts()` must run the cleanup closure.
    #[test]
    fn drop_runs_cleanup() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_clone = flag.clone();

        let (_tx, rx) = tokio::sync::oneshot::channel::<Result<(), StreamPrologueError>>();
        let stream = RegisteredStream::new(dummy_conn_info(), rx).with_cleanup(move || {
            flag_clone.store(true, Ordering::SeqCst);
        });

        drop(stream);
        assert!(
            flag.load(Ordering::SeqCst),
            "cleanup must fire when RegisteredStream is dropped"
        );
    }

    /// `into_parts()` must disarm the cleanup. After the call, dropping the
    /// returned halves must NOT trigger the closure -- the caller has taken
    /// ownership of cleanup responsibility.
    #[test]
    fn into_parts_disarms_cleanup() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_clone = flag.clone();

        let (_tx, rx) = tokio::sync::oneshot::channel::<Result<(), StreamPrologueError>>();
        let stream = RegisteredStream::new(dummy_conn_info(), rx).with_cleanup(move || {
            flag_clone.store(true, Ordering::SeqCst);
        });

        let (conn, provider) = stream.into_parts();
        drop(conn);
        drop(provider);

        assert!(
            !flag.load(Ordering::SeqCst),
            "into_parts() must disarm the cleanup closure"
        );
    }

    #[tokio::test]
    async fn successful_wait_disarms_cleanup() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_clone = flag.clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let stream = RegisteredStream::new(dummy_conn_info(), rx).with_cleanup(move || {
            flag_clone.store(true, Ordering::SeqCst);
        });

        tx.send(Ok(42)).unwrap();
        assert_eq!(stream.wait().await.unwrap().unwrap(), 42);
        assert!(
            !flag.load(Ordering::SeqCst),
            "successful wait must disarm cleanup"
        );
    }

    #[tokio::test]
    async fn failed_prologue_wait_runs_cleanup() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_clone = flag.clone();
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), StreamPrologueError>>();
        let stream = RegisteredStream::new(dummy_conn_info(), rx).with_cleanup(move || {
            flag_clone.store(true, Ordering::SeqCst);
        });
        let error = StreamPrologueError::from_message("worker rejected request");

        tx.send(Err(error.clone())).unwrap();
        assert_eq!(stream.wait().await.unwrap().unwrap_err(), error);
        assert!(
            flag.load(Ordering::SeqCst),
            "failed prologue must run cleanup"
        );
    }

    #[tokio::test]
    async fn closed_provider_wait_runs_cleanup() {
        let flag = Arc::new(AtomicBool::new(false));
        let flag_clone = flag.clone();
        let (tx, rx) = tokio::sync::oneshot::channel::<Result<(), StreamPrologueError>>();
        let stream = RegisteredStream::new(dummy_conn_info(), rx).with_cleanup(move || {
            flag_clone.store(true, Ordering::SeqCst);
        });

        drop(tx);
        assert!(stream.wait().await.is_err());
        assert!(
            flag.load(Ordering::SeqCst),
            "closed provider must run cleanup"
        );
    }
}
