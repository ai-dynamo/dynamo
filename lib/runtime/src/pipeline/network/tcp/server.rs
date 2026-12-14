// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use socket2::{SockRef, Socket, TcpKeepalive};
use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    sync::Arc,
    time::Duration,
};
use tokio_rustls::TlsAcceptor;

/// Bound best-effort worker notification after a response handshake is cancelled.
const HANDSHAKE_CANCEL_CLEANUP_TIMEOUT: Duration = Duration::from_secs(1);

use bytes::Bytes;
use derive_builder::Builder;
use futures::{SinkExt, StreamExt};
use parking_lot::Mutex;

use serde::{Deserialize, Serialize};
use tokio::{
    io::AsyncWriteExt,
    sync::{mpsc, oneshot},
    time,
};
use tokio_util::codec::{FramedRead, FramedWrite};

use super::{
    CallHomeHandshake, ControlMessage, PendingConnections, RegisteredStream, StreamOptions,
    StreamReceiver, StreamSender, TcpStreamConnectionInfo, TwoPartCodec, bind_listener,
};
use crate::discovery::EndpointInstanceId;
use crate::engine::AsyncEngineContext;
use crate::error::{DynamoError, ErrorType};
use crate::pipeline::network::tombstones::InstanceTombstones;
use crate::pipeline::{
    PipelineError,
    network::{
        ResponseService, ResponseStreamPrologue, StreamPrologueError,
        codec::{TwoPartMessage, TwoPartMessageType},
        tcp::StreamType,
    },
};
use crate::utils::ip_resolver::{resolve_host_or_interface, resolve_local_host};
use anyhow::{Result, anyhow as error};

pub use crate::utils::ip_resolver::{DefaultIpResolver, IpResolver};

/// Kernel TCP keepalive for accepted call-home response-stream sockets.
///
/// The frontend only reads these sockets, and a non-streaming worker sends
/// nothing between the prologue and its single final frame, which can take
/// minutes to hours. A worker host that vanishes without FIN or RST would
/// therefore leave the read pending forever. Keepalive probes are answered by
/// a live peer's kernel regardless of application activity, so only an
/// unreachable host fails them. The resulting read error takes the existing
/// path: the stream ends without `complete_final` and surfaces as
/// `Disconnected`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CallHomeKeepalive {
    idle: Duration,
    interval: Duration,
    retries: u32,
}

impl CallHomeKeepalive {
    const DEFAULT_IDLE_SECS: u64 = 30;
    const DEFAULT_INTERVAL_SECS: u64 = 10;
    const DEFAULT_RETRIES: u32 = 3;

    fn from_env() -> Option<Self> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Returns `None` when keepalive is disabled (idle set to `0`).
    /// Unparseable values fall back to the defaults.
    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Option<Self> {
        use crate::config::environment_names::tcp_response_stream as env;

        fn parse<T: std::str::FromStr + Copy + std::fmt::Display>(
            lookup: &impl Fn(&str) -> Option<String>,
            name: &str,
            default: T,
        ) -> T {
            match lookup(name) {
                None => default,
                Some(raw) => raw.trim().parse().unwrap_or_else(|_| {
                    tracing::warn!(%name, value = %raw, %default, "invalid value; using default");
                    default
                }),
            }
        }

        let idle = parse(
            &lookup,
            env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_SECS,
            Self::DEFAULT_IDLE_SECS,
        );
        if idle == 0 {
            return None;
        }
        let interval = parse(
            &lookup,
            env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_INTERVAL_SECS,
            Self::DEFAULT_INTERVAL_SECS,
        )
        .max(1);
        let retries = parse(
            &lookup,
            env::DYN_TCP_RESPONSE_STREAM_KEEPALIVE_RETRIES,
            Self::DEFAULT_RETRIES,
        )
        .max(1);
        Some(Self {
            idle: Duration::from_secs(idle),
            interval: Duration::from_secs(interval),
            retries,
        })
    }

    /// Longest time an unresponsive peer can hold the connection open.
    fn user_timeout(&self) -> Duration {
        self.idle + self.interval * self.retries
    }

    /// Applied to every accepted socket. Probes are answered by a live peer's
    /// kernel even when its receive window is full, so keepalive alone never
    /// closes a healthy request or response stream.
    fn apply(&self, socket: SockRef<'_>) -> std::io::Result<()> {
        let params = TcpKeepalive::new()
            .with_time(self.idle)
            .with_interval(self.interval);
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        let params = params.with_retries(self.retries);
        socket.set_tcp_keepalive(&params)?;
        Ok(())
    }

    /// Handle for setting `TCP_USER_TIMEOUT` once the handshake shows a
    /// response stream. `None` off Linux.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    fn response_user_timeout(&self, socket: SockRef<'_>) -> Option<ResponseUserTimeout> {
        #[cfg(target_os = "linux")]
        match socket.try_clone() {
            Ok(socket) => {
                return Some(ResponseUserTimeout {
                    socket,
                    timeout: self.user_timeout(),
                });
            }
            Err(e) => tracing::warn!(error = %e, "failed to keep socket for tcp user timeout"),
        }
        None
    }
}

/// `TCP_USER_TIMEOUT` for a response stream, applied after the handshake.
///
/// Keepalive only probes while no data is unacknowledged, so a `Stop` or
/// `Kill` frame written to a dead peer would otherwise wait for the kernel's
/// retransmission limit (about 15 minutes). The frontend writes only small
/// control frames on a response stream, so a healthy worker never holds its
/// receive window at zero. Request streams carry bulk input that a busy worker
/// can stop reading, so they do not get this timeout.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct ResponseUserTimeout {
    socket: Socket,
    timeout: Duration,
}

impl ResponseUserTimeout {
    fn apply(self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.socket.set_tcp_user_timeout(Some(self.timeout))?;
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Builder, Default)]
pub struct ServerOptions {
    #[builder(default = "0")]
    pub port: u16,

    /// IP literal, bracketed IPv6 literal, wildcard, or network interface name.
    /// When unset, Dynamo selects a local address automatically.
    /// The field name is retained for source compatibility.
    #[builder(default)]
    pub interface: Option<String>,
}

impl ServerOptions {
    pub fn builder() -> ServerOptionsBuilder {
        ServerOptionsBuilder::default()
    }
}

/// A [`TcpStreamServer`] is a TCP service that listens on a port for incoming response connections.
/// A Response connection is a connection that is established by a client with the intention of sending
/// specific data back to the server.
pub struct TcpStreamServer {
    address: String,
    state: Arc<Mutex<State>>,
}

// pub struct TcpStreamReceiver {
//     address: TcpStreamConnectionInfo,
//     state: Arc<Mutex<State>>,
//     rx: mpsc::Receiver<ResponseType>,
// }

struct RequestedSendConnection {
    context: Arc<dyn AsyncEngineContext>,
    connection: oneshot::Sender<Result<StreamSender, StreamPrologueError>>,
    /// Capacity of the per-stream mpsc buffer between the socket task and the
    /// engine producer; carried from the registration [`StreamOptions`].
    send_buffer_count: usize,
}

struct RequestedRecvConnection {
    context: Arc<dyn AsyncEngineContext>,
    connection: oneshot::Sender<Result<StreamReceiver, StreamPrologueError>>,
    /// Remains addressable after the worker's TCP call-home so discovery
    /// removal can interrupt a stalled response prologue.
    cancellation: tokio_util::sync::CancellationToken,
    /// Capacity of the per-stream mpsc buffer between the socket task and the
    /// engine consumer; carried from the registration [`StreamOptions`].
    send_buffer_count: usize,
    defer_cancellation_until_prologue: bool,
}

/// Build the per-stream data-plane mpsc channel that bridges the socket task
/// and the engine producer/consumer. The capacity is driven by the
/// registration options ([`StreamOptions::send_buffer_count`]) rather than a
/// hard-coded constant; both `process_request_stream` and
/// `process_response_stream` size their channel through this helper. See #10293.
fn data_plane_channel<T>(send_buffer_count: usize) -> (mpsc::Sender<T>, mpsc::Receiver<T>) {
    // `tokio::sync::mpsc::channel` panics on a capacity of 0. Now that the value
    // is caller-configurable via `StreamOptions::send_buffer_count`, clamp to at
    // least 1 so a misconfigured `0` degrades to a minimal buffer instead of
    // panicking the connection handler task.
    mpsc::channel(send_buffer_count.max(1))
}

// /// When registering a new TcpStream on the server, the registration method will return a [`Connections`] object.
// /// This [`Connections`] object will have two [`oneshot::Receiver`] objects, one for the [`TcpStreamSender`] and one for the [`TcpStreamReceiver`].
// /// The [`Connections`] object can be awaited to get the [`TcpStreamSender`] and [`TcpStreamReceiver`] objects; these objects will
// /// be made available when the matching Client has connected to the server.
// pub struct Connections {
//     pub address: TcpStreamConnectionInfo,

//     /// The [`oneshot::Receiver`] for the [`TcpStreamSender`]. Awaiting this object will return the [`TcpStreamSender`] object once
//     /// the client has connected to the server.
//     pub sender: Option<oneshot::Receiver<StreamSender>>,

//     /// The [`oneshot::Receiver`] for the [`TcpStreamReceiver`]. Awaiting this object will return the [`TcpStreamReceiver`] object once
//     /// the client has connected to the server.
//     pub receiver: Option<oneshot::Receiver<StreamReceiver>>,
// }

#[derive(Default)]
struct State {
    tx_subjects: HashMap<String, RequestedSendConnection>,
    rx_subjects: HashMap<String, RequestedRecvConnection>,
    /// Response registrations remain cancellable after `rx_subjects` is
    /// consumed by call-home and until the response prologue is accepted.
    rx_cancellations: HashMap<String, tokio_util::sync::CancellationToken>,
    /// subject UUID -> EndpointInstanceId. Full 4-field key isolates services
    /// that share an endpoint name across namespaces/components.
    subject_instance: HashMap<String, EndpointInstanceId>,
    /// EndpointInstanceId -> tagged subject UUIDs, for batch cancellation on
    /// removal. The `StreamType` tag tells `cancel_instance_streams` which
    /// of `rx_subjects` / `tx_subjects` holds the registration so both halves
    /// of a bidirectional session get dropped together.
    instance_subjects: HashMap<EndpointInstanceId, HashSet<(StreamType, String)>>,
    /// Close the `cancel_instance_streams` vs `associate_instance` race.
    removed_instances: InstanceTombstones,
    handle: Option<tokio::task::JoinHandle<Result<()>>>,
}

struct ResponseRegistrationGuard {
    state: Arc<Mutex<State>>,
    subject: String,
    is_active: bool,
}

impl ResponseRegistrationGuard {
    /// Serialize prologue acceptance with cancellation under the registration lock.
    /// A removed cancellation entry means cancellation already won.
    fn accept(mut self) -> bool {
        self.is_active = false;
        TcpStreamServer::finish_response_stream(&self.state, &self.subject)
    }
}

impl Drop for ResponseRegistrationGuard {
    fn drop(&mut self) {
        if self.is_active {
            TcpStreamServer::finish_response_stream(&self.state, &self.subject);
        }
    }
}

impl TcpStreamServer {
    pub fn local_address(&self) -> Result<SocketAddr> {
        Ok(self.address.parse()?)
    }

    pub fn options_builder() -> ServerOptionsBuilder {
        ServerOptionsBuilder::default()
    }

    pub async fn new(options: ServerOptions) -> Result<Arc<Self>, PipelineError> {
        Self::new_with_resolver(options, DefaultIpResolver).await
    }

    pub async fn new_with_resolver<R: IpResolver>(
        options: ServerOptions,
        resolver: R,
    ) -> Result<Arc<Self>, PipelineError> {
        let resolved_host = if let Some(host_or_interface) = options.interface.as_deref() {
            resolve_host_or_interface(host_or_interface, &resolver).map_err(|error| {
                PipelineError::Generic(format!(
                    "Failed to resolve configured TCP host '{host_or_interface}': {error}"
                ))
            })?
        } else {
            resolve_local_host(&resolver).map_err(|error| {
                PipelineError::Generic(format!("Failed to resolve local IP address: {error}"))
            })?
        };

        if resolved_host.used_loopback_fallback() {
            tracing::warn!(
                bind_ip = %resolved_host.bind_ip(),
                advertise_ip = %resolved_host.advertise_ip(),
                "No usable local IP address found; advertising loopback"
            );
        }

        let state = Arc::new(Mutex::new(State::default()));

        // Build TLS acceptor from environment if cert+key paths are configured.
        let tls_acceptor = Self::build_tls_acceptor().map_err(|e| {
            PipelineError::Generic(format!("Failed to build TCP TLS acceptor: {}", e))
        })?;

        let bind_address = SocketAddr::new(resolved_host.bind_ip(), options.port);
        let local_address = Self::start(bind_address, state.clone(), tls_acceptor)
            .await
            .map_err(|error| {
                PipelineError::Generic(format!("Failed to start TcpStreamServer: {error}"))
            })?;
        let advertised_address =
            SocketAddr::new(resolved_host.advertise_ip(), local_address.port());
        let address = advertised_address.to_string();

        tracing::debug!(%local_address, %advertised_address, "tcp transport service started");

        Ok(Arc::new(Self { address, state }))
    }

    /// Associate one or both halves of a registration with a backend instance.
    ///
    /// `recv_subject` is the response-stream subject (always present on TCP);
    /// `send_subject` is the request-stream subject, set only for
    /// bidirectional sessions. Tracking the send half here is what lets
    /// [`Self::cancel_instance_streams`] drop the request-stream
    /// `tx_subjects` oneshot directly when discovery removes the worker,
    /// instead of relying on the cascade from the recv-side cancellation.
    ///
    /// Returns `false` if the instance is already tombstoned, in which case
    /// both subjects are cancelled immediately and the caller should skip
    /// `send_request` and fail with a migratable `Disconnected` error.
    pub async fn associate_instance(
        &self,
        recv_subject: &str,
        send_subject: Option<&str>,
        id: &EndpointInstanceId,
    ) -> bool {
        let mut state = self.state.lock();
        if state.removed_instances.contains(id) {
            // Instance was already removed -- cancel immediately.
            tracing::warn!(
                recv_subject,
                send_subject,
                namespace = %id.namespace,
                component = %id.component,
                endpoint = %id.endpoint,
                instance_id = id.instance_id,
                "Cancelling subject immediately: instance already removed (tombstoned)"
            );
            state.rx_subjects.remove(recv_subject);
            if let Some(token) = state.rx_cancellations.remove(recv_subject) {
                token.cancel();
            }
            if let Some(s) = send_subject {
                state.tx_subjects.remove(s);
            }
            return false;
        }
        state
            .subject_instance
            .insert(recv_subject.to_string(), id.clone());
        if let Some(s) = send_subject {
            state.subject_instance.insert(s.to_string(), id.clone());
        }
        let entry = state.instance_subjects.entry(id.clone()).or_default();
        entry.insert((StreamType::Response, recv_subject.to_string()));
        if let Some(s) = send_subject {
            entry.insert((StreamType::Request, s.to_string()));
        }
        true
    }

    /// Associate a request-only callback registration with a backend instance.
    /// QUIC response mode still uses TCP for bidirectional request callbacks.
    pub async fn associate_request_instance(&self, subject: &str, id: &EndpointInstanceId) -> bool {
        let mut state = self.state.lock();
        if state.removed_instances.contains(id) {
            state.tx_subjects.remove(subject);
            return false;
        }
        state
            .subject_instance
            .insert(subject.to_string(), id.clone());
        state
            .instance_subjects
            .entry(id.clone())
            .or_default()
            .insert((StreamType::Request, subject.to_string()));
        true
    }

    /// Cancel one pending response-stream registration. Drops the
    /// `oneshot::Sender` so the waiting receiver resolves with `RecvError`.
    pub async fn cancel_recv_stream(&self, subject: &str) {
        let mut state = self.state.lock();
        state.rx_subjects.remove(subject);
        if let Some(token) = state.rx_cancellations.remove(subject) {
            token.cancel();
        }
        if let Some(key) = state.subject_instance.remove(subject)
            && let Some(subjects) = state.instance_subjects.get_mut(&key)
        {
            subjects.remove(&(StreamType::Response, subject.to_string()));
            if subjects.is_empty() {
                state.instance_subjects.remove(&key);
            }
        }
    }

    /// Cancel one pending request-stream registration. Parallel to
    /// [`Self::cancel_recv_stream`]: drops the `tx_subjects` entry and, if
    /// the subject was associated with an instance, clears its
    /// `(StreamType::Request, _)` tag from `instance_subjects` so the per-
    /// instance bookkeeping stays consistent.
    pub async fn cancel_send_stream(&self, subject: &str) {
        let mut state = self.state.lock();
        state.tx_subjects.remove(subject);
        if let Some(key) = state.subject_instance.remove(subject)
            && let Some(subjects) = state.instance_subjects.get_mut(&key)
        {
            subjects.remove(&(StreamType::Request, subject.to_string()));
            if subjects.is_empty() {
                state.instance_subjects.remove(&key);
            }
        }
    }

    /// Cancel all pending stream handshakes for an instance — both response-
    /// side and request-side halves of any bidirectional sessions tracked by
    /// `associate_instance` — and tombstone the id so any racing associate
    /// for the same id cancels too. Returns the number of streams cancelled.
    pub async fn cancel_instance_streams(&self, id: &EndpointInstanceId) -> usize {
        let mut state = self.state.lock();
        state.removed_instances.insert(id);
        let subjects = match state.instance_subjects.remove(id) {
            Some(subjects) => subjects,
            None => return 0,
        };
        let count = subjects.len();
        for (kind, subject) in &subjects {
            match kind {
                StreamType::Response => {
                    state.rx_subjects.remove(subject);
                    if let Some(token) = state.rx_cancellations.remove(subject) {
                        token.cancel();
                    }
                }
                StreamType::Request => {
                    state.tx_subjects.remove(subject);
                }
            }
            state.subject_instance.remove(subject);
        }
        count
    }

    /// Drop the tombstone for an instance that has reappeared in discovery,
    /// so future subjects for that identity are tracked normally.
    pub async fn clear_instance_tombstone(&self, id: &EndpointInstanceId) {
        let mut state = self.state.lock();
        state.removed_instances.remove(id);
    }

    /// Build a TLS acceptor from env vars if `DYN_TCP_TLS_CERT_PATH` and
    /// `DYN_TCP_TLS_KEY_PATH` are set. Validation and diagnostics are shared with
    /// the request-plane server via
    /// [`crate::tls_utils::server_tls_acceptor_config`]; a client CA enables mTLS.
    fn build_tls_acceptor() -> anyhow::Result<Option<TlsAcceptor>> {
        use crate::config::environment_names::tcp_response_stream::tls as env;
        let cert_path = std::env::var(env::DYN_TCP_TLS_CERT_PATH).ok();
        let key_path = std::env::var(env::DYN_TCP_TLS_KEY_PATH).ok();
        let client_ca = std::env::var(env::DYN_TCP_TLS_CLIENT_CA_CERT_PATH).ok();
        Ok(crate::tls_utils::server_tls_acceptor_config(
            "TCP server",
            cert_path.as_deref().map(std::path::Path::new),
            key_path.as_deref().map(std::path::Path::new),
            client_ca.as_deref().map(std::path::Path::new),
        )?
        .map(|config| TlsAcceptor::from(Arc::new(config))))
    }

    async fn start(
        bind_address: SocketAddr,
        state: Arc<Mutex<State>>,
        tls_acceptor: Option<TlsAcceptor>,
    ) -> Result<SocketAddr> {
        let state_clone = state.clone();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<SocketAddr>>();
        {
            let mut guard = state.lock();
            if guard.handle.is_some() {
                panic!("TcpStreamServer already started");
            }
            guard.handle = Some(tokio::spawn(tcp_listener(
                bind_address,
                state_clone,
                tls_acceptor,
                ready_tx,
            )));
        }
        ready_rx.await?
    }

    fn insert_request_stream(&self, subject: String, connection: RequestedSendConnection) {
        self.state.lock().tx_subjects.insert(subject, connection);
    }

    fn insert_response_stream(&self, subject: String, connection: RequestedRecvConnection) {
        let cancellation = connection.cancellation.clone();
        let mut state = self.state.lock();
        state.rx_subjects.insert(subject.clone(), connection);
        state.rx_cancellations.insert(subject, cancellation);
    }

    fn take_request_stream(state: &Mutex<State>, subject: &str) -> Option<RequestedSendConnection> {
        let mut state = state.lock();
        let connection = state.tx_subjects.remove(subject);
        if let Some(key) = state.subject_instance.remove(subject)
            && let Some(subjects) = state.instance_subjects.get_mut(&key)
        {
            subjects.remove(&(StreamType::Request, subject.to_string()));
            if subjects.is_empty() {
                state.instance_subjects.remove(&key);
            }
        }
        connection
    }

    fn take_response_stream(
        state: &Mutex<State>,
        subject: &str,
    ) -> Option<RequestedRecvConnection> {
        state.lock().rx_subjects.remove(subject)
    }

    /// Finish tracking a response registration after its prologue is accepted
    /// or its connection handler exits. Returns whether cancellation had not
    /// already removed the registration.
    fn finish_response_stream(state: &Mutex<State>, subject: &str) -> bool {
        let mut state = state.lock();
        let is_pending = state.rx_cancellations.remove(subject).is_some();
        if let Some(key) = state.subject_instance.remove(subject)
            && let Some(subjects) = state.instance_subjects.get_mut(&key)
        {
            subjects.remove(&(StreamType::Response, subject.to_string()));
            if subjects.is_empty() {
                state.instance_subjects.remove(&key);
            }
        }
        is_pending
    }
}

// todo - possible rename ResponseService to ResponseServer
#[async_trait::async_trait]
impl ResponseService for TcpStreamServer {
    /// Register a new subject and sender with the response subscriber
    /// Produces an RAII object that will deregister the subject when dropped
    ///
    /// we need to register both data in and data out entries
    /// there might be forward pipeline that want to consume the data out stream
    /// and there might be a response stream that wants to consume the data in stream
    /// on registration, we need to specific if we want data-in, data-out or both
    /// this will map to the type of service that is runniing, i.e. Single or Many In //
    /// Single or Many Out
    ///
    /// todo(ryan) - return a connection object that can be awaited. when successfully connected,
    /// can ask for the sender and receiver
    ///
    /// OR
    ///
    /// we make it into register sender and register receiver, both would return a connection object
    /// and when a connection is established, we'd get the respective sender or receiver
    ///
    /// the registration probably needs to be done in one-go, so we should use a builder object for
    /// requesting a receiver and optional sender
    async fn register(&self, options: StreamOptions) -> PendingConnections {
        // oneshot channels to pass back the sender and receiver objects

        let address = self.address.clone();
        tracing::debug!("Registering new TcpStream on {address}");

        let send_stream = if options.enable_request_stream {
            let sender_subject = uuid::Uuid::new_v4().to_string();
            let registry_subject = sender_subject.clone();

            let (pending_sender_tx, pending_sender_rx) = oneshot::channel();

            let connection_info = RequestedSendConnection {
                context: options.context.clone(),
                connection: pending_sender_tx,
                send_buffer_count: options.send_buffer_count,
            };

            let cleanup_subject = sender_subject.clone();
            let cleanup_state = self.state.clone();
            let registered_stream = RegisteredStream::new(
                TcpStreamConnectionInfo {
                    address: address.clone(),
                    subject: sender_subject,
                    context: options.context.id().to_string(),
                    stream_type: StreamType::Request,
                }
                .into(),
                pending_sender_rx,
            )
            .with_cleanup(move || {
                // Drop is sync; fire-and-forget the lock acquisition.
                tokio::spawn(async move {
                    let mut state = cleanup_state.lock();
                    state.tx_subjects.remove(&cleanup_subject);
                    if let Some(key) = state.subject_instance.remove(&cleanup_subject)
                        && let Some(subjects) = state.instance_subjects.get_mut(&key)
                    {
                        subjects.remove(&(StreamType::Request, cleanup_subject.clone()));
                        if subjects.is_empty() {
                            state.instance_subjects.remove(&key);
                        }
                    }
                });
            });

            self.insert_request_stream(registry_subject, connection_info);

            Some(registered_stream)
        } else {
            None
        };

        let recv_stream = if options.enable_response_stream {
            let (pending_recver_tx, pending_recver_rx) = oneshot::channel();
            let receiver_subject = uuid::Uuid::new_v4().to_string();
            let registry_subject = receiver_subject.clone();

            let connection_info = RequestedRecvConnection {
                context: options.context.clone(),
                connection: pending_recver_tx,
                cancellation: tokio_util::sync::CancellationToken::new(),
                send_buffer_count: options.send_buffer_count,
                defer_cancellation_until_prologue: options.defer_cancellation_until_prologue,
            };

            let cleanup_subject = receiver_subject.clone();
            let cleanup_state = self.state.clone();
            let registered_stream = RegisteredStream::new(
                TcpStreamConnectionInfo {
                    address: address.clone(),
                    subject: receiver_subject,
                    context: options.context.id().to_string(),
                    stream_type: StreamType::Response,
                }
                .into(),
                pending_recver_rx,
            )
            .with_cleanup(move || {
                // Drop is sync; fire-and-forget the lock acquisition.
                tokio::spawn(async move {
                    let mut state = cleanup_state.lock();
                    state.rx_subjects.remove(&cleanup_subject);
                    if let Some(token) = state.rx_cancellations.remove(&cleanup_subject) {
                        token.cancel();
                    }
                    if let Some(key) = state.subject_instance.remove(&cleanup_subject)
                        && let Some(subjects) = state.instance_subjects.get_mut(&key)
                    {
                        subjects.remove(&(StreamType::Response, cleanup_subject.clone()));
                        if subjects.is_empty() {
                            state.instance_subjects.remove(&key);
                        }
                    }
                });
            });

            self.insert_response_stream(registry_subject, connection_info);

            Some(registered_stream)
        } else {
            None
        };

        PendingConnections {
            send_stream,
            recv_stream,
        }
    }
}

/// First retry delay applied after an `AcceptFailure::Exhaustion`.
const ACCEPT_BACKOFF_INITIAL_DELAY: Duration = Duration::from_millis(5);
/// Ceiling the retry delay saturates at, so the listener keeps polling often
/// enough to notice recovery while no longer spinning.
const ACCEPT_BACKOFF_MAX_DELAY: Duration = Duration::from_secs(1);
/// Minimum wall-clock interval between two emitted exhaustion summaries.
const ACCEPT_BACKOFF_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// How the listener loop must treat a failed `accept()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptFailure {
    /// The process or the host is out of file descriptors or kernel memory
    /// — see `AcceptBackoff::classify` for the exact errno set. Retrying
    /// immediately cannot succeed, so the loop must back off.
    Exhaustion,
    /// Anything else — a per-connection error that the client is expected to
    /// retry. Keeps the historical warn-and-retry-immediately behavior.
    Ordinary,
}

/// What the caller should do about one exhaustion failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AcceptBackoffAction {
    /// How long to sleep before calling `accept()` again.
    delay: Duration,
    /// `Some(n)` when the caller should emit one summary line, where `n` is the
    /// number of failures suppressed since the previous emission. `None` means
    /// this failure is inside the current rate-limit window and must stay silent.
    log_suppressed: Option<u64>,
}

/// Bounded exponential retry policy for the accept loop, kept deliberately pure:
/// it reads no clock, performs no I/O and never sleeps. The caller supplies the
/// current `Instant` and performs the sleep, which is what lets the retry
/// schedule and the log-rate decision be unit-tested without reproducing the
/// host's file-descriptor limit. Vocabulary mirrors `transports::etcd::connector`'s
/// `BackoffState`.
#[derive(Debug)]
struct AcceptBackoff {
    initial_delay: Duration,
    max_delay: Duration,
    log_interval: Duration,
    current_delay: Duration,
    suppressed: u64,
    last_log_at: Option<std::time::Instant>,
    /// Whether the loop is currently inside an exhaustion episode — the flag
    /// `record_success` checks to tell a real recovery from an ordinary
    /// steady-state accept.
    in_backoff: bool,
}

impl Default for AcceptBackoff {
    fn default() -> Self {
        Self {
            initial_delay: ACCEPT_BACKOFF_INITIAL_DELAY,
            max_delay: ACCEPT_BACKOFF_MAX_DELAY,
            log_interval: ACCEPT_BACKOFF_LOG_INTERVAL,
            current_delay: ACCEPT_BACKOFF_INITIAL_DELAY,
            suppressed: 0,
            last_log_at: None,
            in_backoff: false,
        }
    }
}

impl AcceptBackoff {
    /// Classify an `accept()` error. Only descriptor or kernel-memory exhaustion
    /// gets the backoff treatment; everything else stays on the pre-existing
    /// path so genuinely unexpected failures are not hidden or slowed down.
    fn classify(err: &std::io::Error) -> AcceptFailure {
        #[cfg(unix)]
        {
            // `std::io::ErrorKind` has no stable variant for these errnos, so
            // the raw value is the portable-with-cfg way to recognize them.
            // `EMFILE`/`ENFILE` are descriptor exhaustion; `ENOBUFS`/`ENOMEM`
            // are kernel out-of-memory for the socket. All four make an
            // immediate retry deterministic, so they get the backoff path.
            if matches!(
                err.raw_os_error(),
                Some(libc::EMFILE) | Some(libc::ENFILE) | Some(libc::ENOBUFS) | Some(libc::ENOMEM)
            ) {
                return AcceptFailure::Exhaustion;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = err;
        }
        AcceptFailure::Ordinary
    }

    /// Record one exhaustion failure and return the delay to sleep plus the
    /// rate-limited logging decision. The delay doubles per consecutive failure
    /// and saturates at `max_delay`.
    fn record_exhaustion(&mut self, now: std::time::Instant) -> AcceptBackoffAction {
        self.in_backoff = true;

        let delay = self.current_delay;
        self.current_delay = self.current_delay.saturating_mul(2).min(self.max_delay);

        let due = match self.last_log_at {
            None => true,
            Some(prev) => now.saturating_duration_since(prev) >= self.log_interval,
        };

        let log_suppressed = if due {
            self.last_log_at = Some(now);
            Some(std::mem::take(&mut self.suppressed))
        } else {
            self.suppressed += 1;
            None
        };

        AcceptBackoffAction {
            delay,
            log_suppressed,
        }
    }

    /// Record a successful accept. `Some(suppressed)` only when this success
    /// both ended an exhaustion episode and the shared log-rate window allows
    /// a line — so a listener flapping at the descriptor ceiling cannot emit
    /// an unbounded stream of recovery lines, and a suppressed recovery keeps
    /// its count for the next emission rather than discarding it. The clock
    /// arrives as a closure, not an `Instant`, so the steady-state accept
    /// (every ordinary connection) hits the early return below without
    /// reading a clock at all.
    fn record_success(&mut self, now: impl FnOnce() -> std::time::Instant) -> Option<u64> {
        if !self.in_backoff {
            return None;
        }
        self.current_delay = self.initial_delay;
        self.in_backoff = false;
        let now = now();

        let due = match self.last_log_at {
            None => true,
            Some(prev) => now.saturating_duration_since(prev) >= self.log_interval,
        };
        if !due {
            return None;
        }
        self.last_log_at = Some(now);
        Some(std::mem::take(&mut self.suppressed))
    }
}

/// Apply the accept-loop error policy to one failed `accept()`. Returns the
/// delay that was actually slept — `Duration::ZERO` for ordinary errors, which
/// keep the historical immediate-retry behavior.
async fn handle_accept_error(err: &std::io::Error, backoff: &mut AcceptBackoff) -> Duration {
    match AcceptBackoff::classify(err) {
        AcceptFailure::Ordinary => {
            // the client should retry, so we don't need to abort
            tracing::warn!(error = %err, "failed to accept tcp connection");
            // Gated like the sibling in `handle_connection`: an unconditional
            // stderr write here doubles the log volume of any accept-error storm.
            #[cfg(debug_assertions)]
            eprintln!("failed to accept tcp connection: {}", err);
            Duration::ZERO
        }
        AcceptFailure::Exhaustion => {
            crate::metrics::transport_metrics::TCP_ACCEPT_BACKOFF_TOTAL.inc();
            let action = backoff.record_exhaustion(std::time::Instant::now());
            if let Some(suppressed) = action.log_suppressed {
                tracing::warn!(
                    error = %err,
                    retry_delay_ms = action.delay.as_millis() as u64,
                    suppressed_failures = suppressed,
                    "tcp accept failed: out of file descriptors or kernel memory; backing off before retry"
                );
            }
            time::sleep(action.delay).await;
            action.delay
        }
    }
}

// Type aliases for boxed split halves used throughout the nested handlers below.
type BoxRead = Box<dyn tokio::io::AsyncRead + Unpin + Send>;
type BoxWrite = Box<dyn tokio::io::AsyncWrite + Unpin + Send>;

/// Unblock the requester before attempting any network cleanup. A stalled
/// worker must not keep either the requester or this socket task alive.
async fn cancel_response_handshake(
    connection: oneshot::Sender<Result<StreamReceiver, StreamPrologueError>>,
    registration_guard: Option<ResponseRegistrationGuard>,
    mut writer: FramedWrite<BoxWrite, TwoPartCodec>,
) {
    drop(registration_guard);
    drop(connection);
    let cleanup = async move {
        if let Ok(bytes) = serde_json::to_vec(&ControlMessage::Kill) {
            let _ = writer.send(TwoPartMessage::from_header(bytes.into())).await;
        }
        let _ = writer.into_inner().shutdown().await;
    };
    if time::timeout(HANDSHAKE_CANCEL_CLEANUP_TIMEOUT, cleanup)
        .await
        .is_err()
    {
        tracing::debug!("timed out notifying worker of cancelled response handshake");
    }
}

// this method listens on a tcp port for incoming connections
// new connections are expected to send a protocol specific handshake
// for us to determine the subject they are interested in, in this case,
// we expect the first message to be [`FirstMessage`] from which we find
// the sender, then we spawn a task to forward all bytes from the tcp stream
// to the sender
async fn tcp_listener(
    addr: SocketAddr,
    state: Arc<Mutex<State>>,
    tls_acceptor: Option<TlsAcceptor>,
    read_tx: tokio::sync::oneshot::Sender<Result<SocketAddr>>,
) -> Result<()> {
    let listener = bind_listener(addr)
        .map_err(|e| anyhow::anyhow!("Failed to start TcpListender on {}: {}", addr, e));

    let listener = match listener {
        Ok(listener) => {
            let addr = listener
                .local_addr()
                .map_err(|e| anyhow::anyhow!("Failed get SocketAddr: {:?}", e))
                .unwrap();

            read_tx.send(Ok(addr)).expect("Failed to send ready signal");

            listener
        }
        Err(e) => {
            read_tx.send(Err(e)).expect("Failed to send ready signal");
            return Err(anyhow::anyhow!("Failed to start TcpListender on {}", addr));
        }
    };

    let mut accept_backoff = AcceptBackoff::default();

    let keepalive = CallHomeKeepalive::from_env();
    match keepalive {
        Some(ka) => tracing::debug!(
            idle_secs = ka.idle.as_secs(),
            interval_secs = ka.interval.as_secs(),
            retries = ka.retries,
            user_timeout_secs = ka.user_timeout().as_secs(),
            "tcp keepalive enabled on call-home streams"
        ),
        None => tracing::info!("tcp keepalive disabled on call-home streams"),
    }

    loop {
        // todo - add instrumentation
        // todo - add counter for all accepted connections
        // todo - add gauge for all inflight connections
        // todo - add counter for incoming bytes
        // todo - add counter for outgoing bytes
        let (stream, _addr) = match listener.accept().await {
            Ok((stream, _addr)) => {
                if let Some(suppressed) = accept_backoff.record_success(std::time::Instant::now) {
                    tracing::warn!(
                        suppressed_failures = suppressed,
                        "tcp accept recovered from resource exhaustion"
                    );
                }
                (stream, _addr)
            }
            Err(e) => {
                handle_accept_error(&e, &mut accept_backoff).await;
                continue;
            }
        };

        match stream.set_nodelay(true) {
            Ok(_) => (),
            Err(e) => {
                tracing::warn!("failed to set tcp stream to nodelay: {e}");
            }
        }

        match SockRef::from(&stream).set_linger(Some(std::time::Duration::from_secs(0))) {
            Ok(_) => (),
            Err(e) => {
                tracing::warn!("failed to set tcp stream to linger: {e}");
            }
        }

        let mut response_timeout = None;
        if let Some(keepalive) = keepalive {
            match keepalive.apply(SockRef::from(&stream)) {
                Ok(()) => {
                    response_timeout = keepalive.response_user_timeout(SockRef::from(&stream));
                }
                Err(e) => tracing::warn!(error = %e, "failed to set tcp keepalive"),
            }
        }

        // Spawn per-connection so the accept loop is never blocked by a slow
        // TLS handshake. The handshake is bounded by DYN_TCP_TLS_HANDSHAKE_TIMEOUT_SECS (default 3s).
        let state_clone = state.clone();
        let tls_acceptor_clone = tls_acceptor.clone();
        tokio::spawn(async move {
            let (reader, writer) = if let Some(ref tls) = tls_acceptor_clone {
                match tokio::time::timeout(
                    crate::tls_utils::handshake_timeout(),
                    tls.accept(stream),
                )
                .await
                {
                    Ok(Ok(tls_stream)) => {
                        let (r, w) = tokio::io::split(tls_stream);
                        (Box::new(r) as BoxRead, Box::new(w) as BoxWrite)
                    }
                    Ok(Err(e)) => {
                        tracing::warn!("TLS handshake failed: {e}");
                        return;
                    }
                    Err(_) => {
                        tracing::warn!("TLS handshake timed out");
                        return;
                    }
                }
            } else {
                let (r, w) = tokio::io::split(stream);
                (Box::new(r) as BoxRead, Box::new(w) as BoxWrite)
            };
            handle_connection(reader, writer, state_clone, response_timeout).await;
        });
    }

    // #[instrument(level = "trace"), skip(state)]
    // todo - clone before spawn and trace process_stream
    async fn handle_connection(
        reader: BoxRead,
        writer: BoxWrite,
        state: Arc<Mutex<State>>,
        response_timeout: Option<ResponseUserTimeout>,
    ) {
        let result = process_stream(reader, writer, state, response_timeout).await;
        match result {
            Ok(_) => tracing::trace!("successfully processed tcp connection"),
            Err(e) => {
                tracing::warn!("failed to handle tcp connection: {e}");
                #[cfg(debug_assertions)]
                eprintln!("failed to handle tcp connection: {}", e);
            }
        }
    }

    /// This method is responsible for the internal tcp stream handshake
    /// The handshake will specialize the stream as a request/sender or response/receiver stream
    async fn process_stream(
        read_half: BoxRead,
        write_half: BoxWrite,
        state: Arc<Mutex<State>>,
        response_timeout: Option<ResponseUserTimeout>,
    ) -> Result<()> {
        // attach the codec to the reader and writer to get framed readers and writers
        let mut framed_reader = FramedRead::new(read_half, TwoPartCodec::default());
        let framed_writer = FramedWrite::new(write_half, TwoPartCodec::default());

        // the internal tcp [`CallHomeHandshake`] connects the socket to the requester
        // here we await this first message as a raw bytes two part message
        let first_message =
            tokio::time::timeout(std::time::Duration::from_secs(10), framed_reader.next())
                .await
                .map_err(|_| error!("Timed out waiting for CallHomeHandshake"))?
                .ok_or(error!("Connection closed without a ControlMessage"))??;

        // we await on the raw bytes which should come in as a header only message
        // todo - improve error handling - check for no data
        let handshake: CallHomeHandshake = match first_message.header() {
            Some(header) => serde_json::from_slice(header).map_err(|e| {
                error!(
                    "Failed to deserialize the first message as a valid `CallHomeHandshake`: {e}",
                )
            })?,
            None => {
                return Err(error!("Expected ControlMessage, got DataMessage"));
            }
        };

        // branch here to handle sender stream or receiver stream
        match handshake.stream_type {
            StreamType::Request => {
                process_request_stream(handshake.subject, state, framed_reader, framed_writer).await
            }
            StreamType::Response => {
                if let Some(response_timeout) = response_timeout
                    && let Err(e) = response_timeout.apply()
                {
                    tracing::warn!(error = %e, "failed to set tcp user timeout");
                }
                process_response_stream(handshake.subject, state, framed_reader, framed_writer)
                    .await
            }
        }
    }

    /// Symmetric to [`process_response_stream`] for the upstream→downstream
    /// data direction: deliver the [`StreamSender`] half registered by the
    /// upstream to whoever awaits it, then pump every frame the upstream pushes
    /// into the now-connected TCP socket.
    ///
    /// One difference is that the request stream is **unidirectional**:
    /// the upstream writes data + one closing control message, and the
    /// downstream is not expected to reply: downstream response or inference
    /// error should be returned through response stream. We therefore drop the
    /// read half, on fatal error, downstream should drop the request stream.
    async fn process_request_stream(
        subject: String,
        state: Arc<Mutex<State>>,
        reader: FramedRead<BoxRead, TwoPartCodec>,
        writer: FramedWrite<BoxWrite, TwoPartCodec>,
    ) -> Result<()> {
        // Request stream is unidirectional; we don't read from the downstream.
        drop(reader);

        let request_stream = TcpStreamServer::take_request_stream(&state, &subject).ok_or_else(|| {
            error!(
                "Subject not found: {}; downstream subscriber specified a subject unknown to the upstream publisher",
                subject
            )
        })?;

        let RequestedSendConnection {
            context,
            connection,
            send_buffer_count,
        } = request_stream;

        // Buffer size is driven by the registration options
        // ([`StreamOptions::send_buffer_count`]) rather than hard-coded; the
        // same applies to `process_response_stream`. See #10293.
        let (request_tx, request_rx) = data_plane_channel(send_buffer_count);

        if connection
            .send(Ok(crate::pipeline::network::StreamSender {
                tx: request_tx,
                // Request streams don't carry a downstream-prologue today; the
                // upstream may begin sending immediately.
                prologue: None,
            }))
            .is_err()
        {
            return Err(error!(
                "The requester of the request stream has been dropped before the connection was established"
            ));
        }

        request_stream_send_handler(writer, request_rx, context).await;
        Ok(())
    }

    /// Pump frames the upstream queued on its `StreamSender` into the TCP socket.
    /// The closing control message depends on why the loop exited:
    /// - `context.killed()` → [`ControlMessage::Kill`] (hard cancel notification)
    /// - `context.stopped()` → [`ControlMessage::Stop`] (graceful cancel notification)
    /// - `request_rx` returns `None` → [`ControlMessage::Sentinel`] (clean EOS)
    /// - write error → no control message, the socket is already broken
    ///
    /// The downstream `handle_request_reader` matches on the received variant
    /// and reacts accordingly.
    async fn request_stream_send_handler(
        mut framed_writer: FramedWrite<BoxWrite, TwoPartCodec>,
        mut request_rx: mpsc::Receiver<TwoPartMessage>,
        context: Arc<dyn AsyncEngineContext>,
    ) {
        // Construct the cancellation futures once. Recreating them for every frame clones
        // the context's watch receivers and repeatedly registers/drops Tokio notifications.
        let killed = context.killed();
        let stopped = context.stopped();
        tokio::pin!(killed, stopped);

        let closing_msg: Option<ControlMessage> = loop {
            tokio::select! {
                biased;

                _ = &mut killed => {
                    tracing::trace!("context kill received in request-stream send handler");
                    break Some(ControlMessage::Kill);
                }

                _ = &mut stopped => {
                    tracing::trace!("context stop received in request-stream send handler");
                    break Some(ControlMessage::Stop);
                }

                msg = request_rx.recv() => {
                    match msg {
                        Some(msg) => {
                            if let Err(e) = framed_writer.send(msg).await {
                                tracing::trace!(
                                    "failed to send request-stream frame to downstream: {:?}",
                                    e
                                );
                                break None;
                            }
                        }
                        None => {
                            tracing::trace!("upstream request-stream sender closed; sending sentinel");
                            break Some(ControlMessage::Sentinel);
                        }
                    }
                }
            }
        };

        if let Some(ctrl) = closing_msg
            && let Ok(bytes) = serde_json::to_vec(&ctrl)
            && let Err(err) = framed_writer
                .send(TwoPartMessage::from_header(bytes.into()))
                .await
        {
            tracing::trace!(?err, ?ctrl, "request-stream closing-frame send failed");
        }

        let mut inner = framed_writer.into_inner();
        if let Err(err) = inner.flush().await {
            tracing::trace!(?err, "request-stream socket flush failed");
        }
        if let Err(err) = inner.shutdown().await {
            tracing::trace!(?err, "request-stream socket shutdown failed");
        }
    }

    async fn process_response_stream(
        subject: String,
        state: Arc<Mutex<State>>,
        mut reader: FramedRead<BoxRead, TwoPartCodec>,
        mut writer: FramedWrite<BoxWrite, TwoPartCodec>,
    ) -> Result<()> {
        let response_stream = TcpStreamServer::take_response_stream(&state, &subject).ok_or_else(|| {
            error!("Subject not found: {}; upstream publisher specified a subject unknown to the downsteam subscriber", subject)
        })?;
        let registration_guard = ResponseRegistrationGuard {
            state,
            subject,
            is_active: true,
        };

        // unwrap response_stream
        let RequestedRecvConnection {
            context,
            mut connection,
            cancellation,
            send_buffer_count,
            defer_cancellation_until_prologue,
        } = response_stream;

        // the [`Prologue`]
        // there must be a second control message it indicate the other segment's generate method was successful
        // No timeout here: the worker sends the prologue only after generate() setup completes,
        // which can take arbitrarily long (model load, queue delay, cold start). When
        // DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS is set, the frontend's request-plane
        // dispatch bounds this wait instead, starting from the worker's ACK.
        let prologue = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                cancel_response_handshake(connection, Some(registration_guard), writer).await;
                return Ok(());
            }
            _ = context.killed(), if !defer_cancellation_until_prologue => Err(ControlMessage::Kill),
            _ = connection.closed() => Err(ControlMessage::Kill),
            _ = context.stopped(), if !defer_cancellation_until_prologue => Err(ControlMessage::Stop),
            prologue = reader.next() => Ok(prologue),
        };
        let prologue = match prologue {
            Ok(prologue) => {
                prologue.ok_or(error!("Connection closed without a ControlMessage"))??
            }
            Err(control) => {
                drop(registration_guard);
                let message = "Request cancelled before response stream was established";
                let error = DynamoError::builder()
                    .error_type(ErrorType::Cancelled)
                    .message(message)
                    .build();
                let _ = connection.send(Err(StreamPrologueError::new(message, error)));
                writer
                    .send(TwoPartMessage::from_header(
                        serde_json::to_vec(&control)?.into(),
                    ))
                    .await?;
                writer.close().await?;
                return Ok(());
            }
        };

        // deserialize prologue
        let prologue = match prologue.into_message_type() {
            TwoPartMessageType::HeaderOnly(header) => {
                match serde_json::from_slice::<ResponseStreamPrologue>(&header) {
                    Ok(prologue) => prologue,
                    Err(e) => {
                        // Notify the requester as the sibling arm does. Returning on
                        // `?` alone drops the oneshot un-sent, and the requester then
                        // reports a bare disconnect that names neither the worker's
                        // failure nor this one.
                        let msg = format!("malformed prologue: {e}");
                        let _ =
                            connection.send(Err(StreamPrologueError::from_message(msg.clone())));
                        return Err(error!(msg));
                    }
                }
            }
            _ => {
                // Worker sent a non-HeaderOnly frame in the prologue slot
                // (protocol violation, version skew, corruption). Notify the
                // requester so the generate call chain fails cleanly, then
                // return Err so the connection task ends without panicking.
                let msg = "malformed prologue: expected HeaderOnly ControlMessage";
                let _ = connection.send(Err(StreamPrologueError::from_message(msg)));
                return Err(error!(msg));
            }
        };

        // await the control message of GTG or Error, if error, then connection.send(Err(String)), which should fail the
        // generate call chain
        //
        // note: this second control message might be delayed, but the expensive part of setting up the connection
        // is both complete and ready for data flow; awaiting here is not a performance hit or problem and it allows
        // us to trace the initial setup time vs the time to prologue
        if let Some(error) = prologue.error {
            let returned = error!("Received error prologue: {error}");
            // Forward the worker's typed error so the requesting side can classify
            // the failure instead of parsing the message. An older worker sends none.
            let _ = connection.send(Err(StreamPrologueError {
                message: error,
                typed_error: prologue.typed_error,
            }));
            return Err(returned);
        }

        // Discovery removal prevents new work but does not abort an established
        // response stream. From this point normal transport failure or the
        // request context owns cancellation.
        if !registration_guard.accept() {
            cancel_response_handshake(connection, None, writer).await;
            return Ok(());
        }

        // Buffer size is driven by the registration options
        // ([`StreamOptions::send_buffer_count`]) rather than hard-coded; the
        // same applies to `process_request_stream`. See #10293.
        let (response_tx, response_rx) = data_plane_channel(send_buffer_count);

        if connection
            .send(Ok(crate::pipeline::network::StreamReceiver {
                rx: response_rx.into(),
            }))
            .is_err()
        {
            return Err(error!(
                "The requester of the stream has been dropped before the connection was established"
            ));
        }

        let (control_tx, control_rx) = mpsc::channel::<ControlMessage>(1);

        // sender task
        // issues control messages to the sender and when finished shuts down the socket
        // this should be the last task to finish and must
        let send_task = tokio::spawn(network_send_handler(writer, control_rx));

        // forward task
        let recv_task = tokio::spawn(network_receive_handler(
            reader,
            response_tx,
            control_tx,
            context.clone(),
        ));

        // check the results of each of the tasks
        let (monitor_result, forward_result) = tokio::join!(send_task, recv_task);

        monitor_result?;
        forward_result?;

        Ok(())
    }

    async fn network_receive_handler(
        mut framed_reader: FramedRead<BoxRead, TwoPartCodec>,
        response_tx: mpsc::Sender<Bytes>,
        control_tx: mpsc::Sender<ControlMessage>,
        context: Arc<dyn AsyncEngineContext>,
    ) {
        // These futures stay pending across frames. Constructing them inside the loop clones
        // watch receivers and registers/drops notifications for every streamed token.
        let response_closed = response_tx.closed();
        let killed = context.killed();
        let stopped = context.stopped();
        tokio::pin!(response_closed, killed, stopped);

        // loop over reading the tcp stream and checking if the writer is closed
        let mut can_stop = true;
        loop {
            tokio::select! {
                biased;

                _ = &mut response_closed => {
                    tracing::trace!("response channel closed before the client finished writing data");
                    let _ = control_tx.send(ControlMessage::Kill).await;
                    break;
                }

                _ = &mut killed => {
                    tracing::trace!("context kill signal received; shutting down");
                    let _ = control_tx.send(ControlMessage::Kill).await;
                    break;
                }

                _ = &mut stopped, if can_stop => {
                    tracing::trace!("context stop signal received; shutting down");
                    // `stopped` is now complete; keep this branch disabled because polling
                    // the same completed async future again would panic.
                    can_stop = false;
                    let _ = control_tx.send(ControlMessage::Stop).await;
                }

                msg = framed_reader.next() => {
                    match msg {
                        Some(Ok(msg)) => {
                            let (header, data) = msg.into_parts();

                            // received a control message
                            if !header.is_empty() {
                                match process_control_message(header) {
                                    Ok(ControlAction::Shutdown) => {
                                        if !data.is_empty() {
                                            // Sentinel-with-data is a protocol
                                            // violation; kill this stream, don't
                                            // assert!() the process down.
                                            tracing::warn!(
                                                data_len = data.len(),
                                                "client sent Sentinel with data (protocol violation); killing stream"
                                            );
                                            let _ = control_tx.send(ControlMessage::Kill).await;
                                            break;
                                        }
                                        tracing::trace!("received sentinel message; shutting down");
                                        break;
                                    }
                                    Err(e) => {
                                        // Malformed control message — kill only
                                        // this stream.
                                        tracing::warn!(err = ?e, "malformed control message, closing connection");
                                        let _ = control_tx.send(ControlMessage::Kill).await;
                                        break;
                                    }
                                }
                            }

                            if !data.is_empty()
                                && let Err(err) = response_tx.send(data).await {
                                    tracing::debug!(?err, "forwarding body/data to response channel failed");
                                    let _ = control_tx.send(ControlMessage::Kill).await;
                                    break;
                                };
                        }
                        Some(Err(e)) => {
                            // TCP RST or decode error from worker — kill only
                            // this stream.
                            tracing::warn!(err = ?e, "tcp stream read error from worker, closing connection");
                            let _ = control_tx.send(ControlMessage::Kill).await;
                            break;
                        }
                        None => {
                            // this is allowed but we try to avoid it
                            // the logic is that the client will tell us when its is done and the server
                            // will close the connection naturally when the sentinel message is received
                            // the client closing early represents a transport error outside the control of the
                            // transport library
                            tracing::trace!("tcp stream was closed by client");
                            break;
                        }
                    }
                }

            }
        }
    }

    async fn network_send_handler(
        socket_tx: FramedWrite<BoxWrite, TwoPartCodec>,
        control_rx: mpsc::Receiver<ControlMessage>,
    ) {
        let mut socket_tx = socket_tx;
        let mut control_rx = control_rx;

        while let Some(control_msg) = control_rx.recv().await {
            // Sentinel is a worker→frontend message; receiving one here means
            // a producer is buggy. Skip rather than asserting — a stream-level
            // bug must not panic the worker.
            if matches!(control_msg, ControlMessage::Sentinel) {
                tracing::warn!("received sentinel on send-side control channel; dropping");
                continue;
            }
            let bytes = match serde_json::to_vec(&control_msg) {
                Ok(b) => b,
                Err(e) => {
                    // Closed enum of small variants; serialization shouldn't
                    // fail. If it ever does, log and skip rather than panic.
                    tracing::warn!(err = ?e, ?control_msg, "failed to serialize control message");
                    continue;
                }
            };
            let message = TwoPartMessage::from_header(bytes.into());
            match socket_tx.send(message).await {
                Ok(_) => tracing::debug!(?control_msg, "issued control message"),
                Err(e) => {
                    tracing::debug!(err = ?e, ?control_msg, "failed to send control message")
                }
            }
        }

        let mut inner = socket_tx.into_inner();
        if let Err(e) = inner.flush().await {
            tracing::debug!("failed to flush socket: {e}");
        }
        if let Err(e) = inner.shutdown().await {
            tracing::debug!("failed to shutdown socket: {e}");
        }
    }
}

enum ControlAction {
    Shutdown,
}

fn process_control_message(message: Bytes) -> Result<ControlAction> {
    match serde_json::from_slice::<ControlMessage>(&message)? {
        ControlMessage::Sentinel => {
            // the client issued a sentinel message
            // it has finished writing data and is now awaiting the server to close the connection
            tracing::trace!("sentinel received; shutting down");
            Ok(ControlAction::Shutdown)
        }
        ControlMessage::Kill | ControlMessage::Stop => {
            // Worker→frontend control direction only carries Sentinel. Kill/Stop
            // here is a protocol violation; the caller turns this Err into a
            // stream-local Kill rather than a process-fatal event.
            anyhow::bail!("unexpected control message on response stream");
        }
    }
}

#[cfg(test)]
mod tests;
