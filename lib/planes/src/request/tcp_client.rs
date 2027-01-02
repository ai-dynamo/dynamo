// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TCP Request Plane Client
//!
//! Lock-free, LRU-based shared connection pool with round-robin selection.
//! Connections are Arc-wrapped and shared across concurrent requests.
//! The hot path (per-request) is fully lock-free: ArcSwap + atomic round-robin + SegQueue push.
//! The cold path (connect/prune) uses a Mutex on the LRU cache.
//! Writer tasks batch request header/body chunks with vectored writes, preserving
//! large request payloads as Bytes instead of copying them into flattened buffers.

use super::unified_client::{ClientStats, Headers, RequestPlaneClient};
use crate::codec::{TcpRequestFrame, TcpRequestMessage, check_tcp_request_max_message_size};
use crate::get_tcp_max_message_size;
use crate::transport_metrics::{TCP_BYTES_RECEIVED_TOTAL, TCP_BYTES_SENT_TOTAL, TCP_ERRORS_TOTAL};
use anyhow::Result;
use async_trait::async_trait;
use bytes::{Buf, Bytes, BytesMut};
use crossbeam_queue::SegQueue;
use dashmap::DashMap;
use dynamo_error::{DynamoError, ErrorType, match_error_chain};
use futures::{StreamExt, future::poll_fn};
use lru::LruCache;
use std::collections::VecDeque;
use std::io::{self, IoSlice};
use std::net::SocketAddr;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;

type BoxRead = Box<dyn AsyncRead + Unpin + Send>;
type BoxWrite = Box<dyn AsyncWrite + Unpin + Send>;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio_util::codec::FramedRead;

/// Default timeout for TCP request acknowledgment
const DEFAULT_TCP_REQUEST_TIMEOUT_SECS: u64 = 5;

pub const MAX_MESSAGE_SIZE_USER_MESSAGE: &str = "Request payload is too large for this deployment. Reduce the input size or metadata size and retry.";
const INVALID_REQUEST_USER_MESSAGE: &str = "Request cannot be encoded for this deployment. Reduce the endpoint path, metadata, or payload size and retry.";

/// Default connection pool size per host.
/// Ceiling: DEFAULT_POOL_SIZE(100) x REQUEST_CHANNEL_BUFFER(1024) = 102,400 concurrent
/// slots per host. At sub-10ms transport latency only a handful of connections are
/// ever active simultaneously; the remainder are opened on-demand by should_grow().
const DEFAULT_POOL_SIZE: usize = 100;

/// Admission semaphore permits (and pipelining depth) per connection.
/// Raised from 256 to 1024 for high-throughput frontends (1M+ RPS across ~100 backends).
/// At 1ms round-trip a single connection already supports ~1,000 concurrent requests,
/// so deeper pipelining avoids unnecessary connection proliferation and lets the
/// writer task keep byte-bounded batches in flight at high rate.
/// Head-of-line blocking stays acceptable because the TCP transport layer targets
/// sub-ms latency; later requests rarely wait long behind earlier ones.
/// Per-host ceiling: DEFAULT_POOL_SIZE(100) x REQUEST_CHANNEL_BUFFER(1024) = 102,400.
const REQUEST_CHANNEL_BUFFER: usize = 1024;

/// Maximum retries when another task is connecting (prevents unbounded recursion)
const MAX_CONNECT_RETRIES: usize = 5;

/// `HostPool::dial_outcome` bit set when the latest dial failed
const DIAL_FAILED: u64 = 1;

/// Default global connect concurrency limit across all hosts
const DEFAULT_GLOBAL_CONNECT_LIMIT: usize = 64;

/// Default idle host TTL in seconds before cleanup
const DEFAULT_HOST_IDLE_TTL_SECS: u64 = 300;

/// Spin loop limit before falling back to async Notify in writer task
const WRITER_SPIN_LIMIT: u32 = 64;

/// Soft limit for queued bytes in the TCP writer buffer.
const WRITER_SOFT_WRITE_BUF_LIMIT: usize = 65_535;

/// Buffers smaller than this are coalesced into the writer's flattened buffer.
const WRITE_FLATTEN_THRESHOLD: usize = 4096;

/// Number of chunks passed to one vectored write call.
const WRITE_VECTORED_CHUNKS: usize = 64;

/// Check if latency tracing is enabled via environment
fn latency_trace_enabled() -> bool {
    dynamo_transports::config::env_is_truthy("DYN_TCP_LATENCY_TRACE")
}

/// TCP request plane configuration
#[derive(Debug, Clone)]
pub struct TcpRequestConfig {
    /// Request timeout
    pub request_timeout: Duration,
    /// Maximum connections per host
    pub pool_size: usize,
    /// Connect timeout
    pub connect_timeout: Duration,
    /// Request channel buffer size
    pub channel_buffer: usize,
}

impl Default for TcpRequestConfig {
    fn default() -> Self {
        Self {
            request_timeout: Duration::from_secs(DEFAULT_TCP_REQUEST_TIMEOUT_SECS),
            pool_size: DEFAULT_POOL_SIZE,
            connect_timeout: Duration::from_secs(5),
            channel_buffer: REQUEST_CHANNEL_BUFFER,
        }
    }
}

impl TcpRequestConfig {
    /// Create configuration from environment variables
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    fn from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let mut config = Self::default();

        if let Some(val) = lookup("DYN_TCP_REQUEST_TIMEOUT")
            && let Ok(timeout) = val.parse::<u64>()
        {
            config.request_timeout = Duration::from_secs(timeout);
        }

        if let Some(val) = lookup("DYN_TCP_POOL_SIZE")
            && let Ok(size) = val.parse::<usize>()
        {
            config.pool_size = size;
        }

        if let Some(val) = lookup("DYN_TCP_CONNECT_TIMEOUT")
            && let Ok(timeout) = val.parse::<u64>()
        {
            config.connect_timeout = Duration::from_secs(timeout);
        }

        if let Some(val) = lookup("DYN_TCP_CHANNEL_BUFFER")
            && let Ok(size) = val.parse::<usize>()
        {
            config.channel_buffer = size;
        }

        config
    }
}

/// Pending request in the lock-free submit queue
struct PendingRequest {
    /// Request frame split into header and payload chunks.
    frame: TcpRequestFrame,
    /// Oneshot channel to send response back to caller
    response_tx: oneshot::Sender<Result<Bytes>>,
}

/// Buffered TCP writer for header coalescing and chunked payload writes.
///
/// Protocol headers and payloads smaller than `WRITE_FLATTEN_THRESHOLD` are
/// coalesced into `flattened_writes`, while larger payloads stay as `Bytes`
/// chunks in `write_buf`. This preserves the large-payload zero-copy path
/// without turning deep drains into a heap-allocated iovec list or an
/// unbounded all-available-request batch.
struct TcpWriteBuffer {
    // Moving or relocating these Bytes handles does not copy their backing buffers.
    write_buf: VecDeque<Bytes>,
    flattened_writes: BytesMut,
    write_buf_len: usize,
}

impl TcpWriteBuffer {
    fn new() -> Self {
        Self {
            write_buf: VecDeque::with_capacity(WRITE_VECTORED_CHUNKS),
            flattened_writes: BytesMut::new(),
            write_buf_len: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.write_buf_len == 0
    }

    fn is_full(&self) -> bool {
        self.write_buf_len >= WRITER_SOFT_WRITE_BUF_LIMIT
    }

    fn queued_len(&self) -> usize {
        self.write_buf_len
    }

    fn clear(&mut self) {
        self.write_buf.clear();
        self.flattened_writes.clear();
        self.write_buf_len = 0;
    }

    fn push_frame(&mut self, frame: TcpRequestFrame) {
        self.write(frame.header);
        self.write(frame.payload);
    }

    fn write(&mut self, buf: Bytes) {
        if buf.is_empty() {
            return;
        }

        self.write_buf_len += buf.len();
        if buf.len() < WRITE_FLATTEN_THRESHOLD {
            // One bounded copy coalesces small chunks and limits writev fragmentation.
            self.flattened_writes.extend_from_slice(&buf);
        } else {
            self.flush_flattened();
            self.write_buf.push_back(buf);
        }
    }

    fn flush_flattened(&mut self) {
        if !self.flattened_writes.is_empty() {
            self.write_buf
                .push_back(self.flattened_writes.split().freeze());
        }
    }

    async fn write_all<W>(&mut self, writer: &mut W) -> io::Result<usize>
    where
        W: AsyncWrite + Unpin,
    {
        self.flush_flattened();

        let mut total_written = 0usize;
        while !self.write_buf.is_empty() {
            let n = {
                let mut writes = [IoSlice::new(b""); WRITE_VECTORED_CHUNKS];
                let mut writes_len = 0usize;
                for buf in self.write_buf.iter().take(WRITE_VECTORED_CHUNKS) {
                    writes[writes_len] = IoSlice::new(buf.as_ref());
                    writes_len += 1;
                }

                poll_fn(|cx| Pin::new(&mut *writer).poll_write_vectored(cx, &writes[..writes_len]))
                    .await?
            };

            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write TCP request chunks",
                ));
            }

            total_written += n;
            self.advance(n);
        }

        Ok(total_written)
    }

    fn advance(&mut self, mut n: usize) {
        debug_assert!(
            n <= self.write_buf_len,
            "TCP writer advanced {n} bytes but only {} bytes are queued",
            self.write_buf_len
        );
        self.write_buf_len = self.write_buf_len.saturating_sub(n);
        while n > 0 {
            let Some(front) = self.write_buf.front_mut() else {
                debug_assert_eq!(
                    n, 0,
                    "TCP writer advanced {n} bytes past the end of the chunk queue"
                );
                break;
            };

            if n < front.len() {
                front.advance(n);
                break;
            }

            n -= front.len();
            self.write_buf.pop_front();
        }
    }
}

/// RAII guard that decrements the inflight counter on drop.
///
/// Guarantees `fetch_sub` runs on ALL exit paths from `send_request`:
/// - Normal return (success or `?` propagation)
/// - `tokio::time::timeout` cancellation (future dropped mid-await)
/// - Any other future drop (e.g., `select!` branch cancellation)
///
/// Without this guard, a timeout drops the future at `response_rx.await`
/// and the `fetch_sub` below it is never reached, permanently inflating
/// the inflight counter and poisoning `available_capacity()`.
struct InflightGuard(Arc<AtomicU64>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        // Release: pairs with the Acquire loads in available_capacity() and
        // cleanup_idle_hosts() so the decrement is visible to any reader that
        // subsequently observes the updated counter value.
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// RAII guard that resets the `connecting` CAS gate on drop.
///
/// After winning the CAS (`connecting` set to `true`), two subsequent
/// await points in `ensure_capacity_or_heal` are cancellation-unsafe:
///
/// 1. `connect_limiter.acquire().await` — if the enclosing Tokio future is
///    dropped here, `connecting` stays `true` forever and the existing
///    `map_err` closure only runs when the `Semaphore` is *closed*, not on
///    cancellation.
/// 2. `TcpConnection::connect(...).await` — if cancelled here, the explicit
///    `self.connecting.store(false)` below the await is never reached.
///
/// In both cases callers that lost the CAS race will block on
/// `connect_notify.notified()` until their `connect_timeout` expires, then
/// retry the CAS — but `connecting` is still `true`, so they time out again,
/// permanently stalling pool growth for the affected host.
///
/// Fix: construct this guard immediately after the CAS succeeds. Its Drop
/// unconditionally resets `connecting` and wakes waiters, covering every exit
/// path: normal return (Ok/Err), `?` propagation, and future cancellation.
/// Double-reset (store false when already false) and double-notify (wake an
/// empty waiter set) are both no-ops, so explicit cleanup calls in the success
/// and error branches are left in place for readability without any risk.
struct ConnectingGuard<'a> {
    connecting: &'a AtomicBool,
    notify: &'a tokio::sync::Notify,
}

impl Drop for ConnectingGuard<'_> {
    fn drop(&mut self) {
        self.connecting.store(false, Ordering::Release);
        self.notify.notify_waiters();
    }
}

/// TCP connection with lock-free submit and batched write/read tasks.
///
/// Design: SegQueue submit → batched writer task → reader task → oneshot response
/// - Callers push to SegQueue (lock-free, ~20-40ns)
/// - Writer task drains queue into chunk vectors, preserving payload Bytes
/// - Reader task uses framed codec, pops response_tx from SegQueue
/// - FIFO ordering: writer pushes ALL response_txs AFTER write_all succeeds
struct TcpConnection {
    /// Lock-free queue for callers to submit requests
    submit_queue: Arc<SegQueue<PendingRequest>>,
    /// Notify to wake writer when submit_queue transitions from empty
    writer_notify: Arc<tokio::sync::Notify>,
    /// Writer task handle for cleanup
    writer_handle: Arc<JoinHandle<()>>,
    /// Reader task handle for cleanup
    reader_handle: Arc<JoinHandle<()>>,
    /// Health status (false if tasks have failed)
    healthy: Arc<AtomicBool>,
    /// Set once a request timed out here while the peer sent nothing. The pool stops
    /// handing the connection out, but requests already on it can still finish.
    retired: AtomicBool,
    /// Response frames read so far, to tell a silent peer from a slow one.
    responses_read: Arc<AtomicU64>,
    /// Closed for new submissions once the writer begins its terminal drain path.
    /// This closes the race where a request can enqueue after the final drain pass
    /// and then wait until the outer request timeout.
    closed: Arc<AtomicBool>,
    /// Number of in-flight requests (for capacity heuristic)
    inflight: Arc<AtomicU64>,
    /// Max inflight for capacity heuristic (matches channel_buffer)
    channel_buffer: usize,
    /// Bounded admission semaphore (permits == channel_buffer).
    /// Callers must acquire a permit before pushing to submit_queue,
    /// enforcing channel_buffer as a hard limit and preventing unbounded
    /// SegQueue growth and heap OOM under sustained overload.
    /// Permit is held for the lifetime of the call and released on drop
    /// (success, error via `?`, or timeout/cancel future drop).
    admission: Arc<tokio::sync::Semaphore>,
    #[cfg(test)]
    post_enqueue_barrier: Option<Arc<tokio::sync::Barrier>>,
}

/// Cached TLS connector for the request plane. Built once from env vars.
static REQUEST_PLANE_TLS_CONNECTOR: once_cell::sync::OnceCell<Option<TlsConnector>> =
    once_cell::sync::OnceCell::new();

fn get_request_plane_tls_connector() -> anyhow::Result<&'static Option<TlsConnector>> {
    REQUEST_PLANE_TLS_CONNECTOR.get_or_try_init(build_request_plane_tls_connector_from_env)
}

/// Build the request-plane client TLS connector from the `DYN_TCP_TLS_*`
/// environment. Returns `None` when no TLS is requested (no CA, not insecure,
/// no client identity). Split out from the `OnceCell` init so the env parsing
/// can be unit-tested directly.
fn build_request_plane_tls_connector_from_env() -> anyhow::Result<Option<TlsConnector>> {
    use dynamo_transports::config::environment_names::tcp_response_stream::tls as env;
    let ca_cert_path = std::env::var(env::DYN_TCP_TLS_CA_CERT_PATH).ok();
    let insecure = dynamo_transports::config::env_is_truthy(env::DYN_TCP_TLS_INSECURE);
    let client_cert = std::env::var(env::DYN_TCP_TLS_CLIENT_CERT_PATH).ok();
    let client_key = std::env::var(env::DYN_TCP_TLS_CLIENT_KEY_PATH).ok();
    build_request_plane_tls_connector(
        ca_cert_path.as_deref().map(std::path::Path::new),
        insecure,
        client_cert.as_deref().map(std::path::Path::new),
        client_key.as_deref().map(std::path::Path::new),
    )
}

/// Build the request-plane client TLS connector from explicit paths. Presents
/// the client certificate/key for mTLS and fails closed on incomplete TLS
/// settings. Returns `None` when no TLS is requested.
fn build_request_plane_tls_connector(
    ca_cert_path: Option<&std::path::Path>,
    insecure: bool,
    client_cert: Option<&std::path::Path>,
    client_key: Option<&std::path::Path>,
) -> anyhow::Result<Option<TlsConnector>> {
    let tls_requested =
        ca_cert_path.is_some() || insecure || client_cert.is_some() || client_key.is_some();
    if !tls_requested {
        return Ok(None);
    }
    use dynamo_transports::config::environment_names::tcp_response_stream::tls as env;
    // Validate the client identity pair before the CA check so a lone cert/key
    // produces the accurate "set both" error rather than a misleading CA error.
    if client_cert.is_some() != client_key.is_some() {
        anyhow::bail!(
            "both {} and {} must be set together to present a client identity",
            env::DYN_TCP_TLS_CLIENT_CERT_PATH,
            env::DYN_TCP_TLS_CLIENT_KEY_PATH,
        );
    }
    if !insecure && ca_cert_path.is_none() {
        anyhow::bail!(
            "Request plane TLS is enabled but {} is not set and {} is not true; \
             provide a CA cert or set insecure mode for development",
            env::DYN_TCP_TLS_CA_CERT_PATH,
            env::DYN_TCP_TLS_INSECURE,
        );
    }
    let tls_config = dynamo_transports::tls_utils::client_tls_config(
        ca_cert_path,
        insecure,
        client_cert,
        client_key,
    )?;
    Ok(Some(TlsConnector::from(std::sync::Arc::new(tls_config))))
}

impl Drop for TcpConnection {
    fn drop(&mut self) {
        self.healthy.store(false, Ordering::Relaxed);
        self.closed.store(true, Ordering::Release);
        self.admission.close();
        self.writer_notify.notify_one();
        self.writer_handle.abort();
        self.reader_handle.abort();
    }
}

impl TcpConnection {
    /// Create a new connection with lock-free submit and batched write/read tasks
    async fn connect(addr: SocketAddr, timeout: Duration, channel_buffer: usize) -> Result<Self> {
        Self::connect_with_connector(
            addr,
            timeout,
            channel_buffer,
            get_request_plane_tls_connector()?.as_ref(),
        )
        .await
    }

    /// Like [`TcpConnection::connect`], but with an explicitly supplied TLS
    /// connector instead of the process-global `REQUEST_PLANE_TLS_CONNECTOR`.
    /// This lets tests drive the real connect/handshake/reader/writer path with a
    /// per-test connector, without initializing (and poisoning) the cached one.
    async fn connect_with_connector(
        addr: SocketAddr,
        timeout: Duration,
        channel_buffer: usize,
        connector: Option<&TlsConnector>,
    ) -> Result<Self> {
        let stream = tokio::time::timeout(timeout, TcpStream::connect(addr))
            .await
            .map_err(|_| {
                cannot_connect_error(addr, anyhow::anyhow!("TCP connect timeout to {}", addr))
            })?
            .map_err(|e| cannot_connect_error(addr, e.into()))?;

        // Configure socket for lower latency
        Self::configure_socket(&stream)?;

        let (read_half, write_half): (BoxRead, BoxWrite) = if let Some(connector) = connector {
            use dynamo_transports::config::environment_names::tcp_response_stream::tls as env;
            let server_name = match std::env::var(env::DYN_TCP_TLS_SERVER_NAME) {
                Ok(name) => rustls::pki_types::ServerName::try_from(name)
                    .map_err(|e| anyhow::anyhow!("invalid TLS server name: {e}"))?,
                Err(_) => rustls::pki_types::ServerName::IpAddress(addr.ip().into()),
            };
            let tls_stream = tokio::time::timeout(
                dynamo_transports::tls_utils::handshake_timeout(),
                connector.connect(server_name, stream),
            )
            .await
            .map_err(|_| {
                cannot_connect_error(
                    addr,
                    anyhow::anyhow!("Request plane TLS handshake timed out to {}", addr),
                )
            })?
            .map_err(|e| {
                cannot_connect_error(
                    addr,
                    anyhow::anyhow!("Request plane TLS handshake failed to {}: {e}", addr),
                )
            })?;
            let (r, w) = tokio::io::split(tls_stream);
            (Box::new(r), Box::new(w))
        } else {
            let (r, w) = tokio::io::split(stream);
            (Box::new(r), Box::new(w))
        };

        let submit_queue = Arc::new(SegQueue::new());
        let response_queue = Arc::new(SegQueue::new());
        let writer_notify = Arc::new(tokio::sync::Notify::new());
        let healthy = Arc::new(AtomicBool::new(true));
        let closed = Arc::new(AtomicBool::new(false));
        let inflight = Arc::new(AtomicU64::new(0));
        let responses_read = Arc::new(AtomicU64::new(0));
        let admission = Arc::new(tokio::sync::Semaphore::new(channel_buffer));

        // Spawn writer task (vectored writes over header/body chunks)
        let writer_handle = {
            let submit_q = submit_queue.clone();
            let response_q = response_queue.clone();
            let notify = writer_notify.clone();
            let healthy = healthy.clone();
            let closed = closed.clone();
            let admission = admission.clone();
            tokio::spawn(async move {
                if let Err(e) = Self::writer_task(
                    write_half,
                    submit_q,
                    response_q,
                    notify,
                    healthy.clone(),
                    closed.clone(),
                )
                .await
                {
                    tracing::debug!("Writer task failed for {}: {}", addr, e);
                    // healthy and closed are already set inside writer_task before
                    // drain_pending; these are idempotent backstops.
                    healthy.store(false, Ordering::Relaxed);
                    closed.store(true, Ordering::Release);
                    // Unblock any callers currently waiting to acquire a permit
                    // so they fail fast via the post-acquire health re-check.
                    admission.close();
                }
            })
        };

        // Spawn reader task (passes writer_notify so reader can wake writer on exit)
        let reader_handle = {
            let response_q = response_queue.clone();
            let healthy = healthy.clone();
            let writer_notify = writer_notify.clone();
            let responses_read = responses_read.clone();
            let admission = admission.clone();
            tokio::spawn(async move {
                if let Err(e) = Self::reader_task(
                    read_half,
                    response_q,
                    healthy.clone(),
                    writer_notify,
                    responses_read,
                )
                .await
                {
                    tracing::debug!("Reader task failed for {}: {}", addr, e);
                    healthy.store(false, Ordering::Relaxed);
                    // Unblock any callers currently waiting to acquire a permit.
                    admission.close();
                }
            })
        };

        Ok(Self {
            submit_queue,
            writer_notify,
            writer_handle: Arc::new(writer_handle),
            reader_handle: Arc::new(reader_handle),
            healthy,
            retired: AtomicBool::new(false),
            responses_read,
            closed,
            inflight,
            channel_buffer,
            admission,
            #[cfg(test)]
            post_enqueue_barrier: None,
        })
    }

    /// Configure socket for ultra-low latency based on dyn-transports patterns
    fn configure_socket(stream: &TcpStream) -> Result<()> {
        use socket2::SockRef;

        let sock_ref = SockRef::from(stream);

        // TCP_NODELAY - disable Nagle's algorithm for immediate send
        sock_ref.set_nodelay(true)?;

        // Buffer sizes are left to the kernel: an explicit SO_SNDBUF or SO_RCVBUF is clamped to
        // net.core.{w,r}mem_max (208 KiB by default) and turns autotuning off.

        // Advanced Linux optimizations for ultra-low latency (optional feature)
        #[cfg(feature = "tcp-low-latency")]
        {
            use std::os::unix::io::AsRawFd;

            unsafe {
                let fd = stream.as_raw_fd();

                // TCP_QUICKACK - minimize ACK delay
                let quickack: libc::c_int = 1;
                libc::setsockopt(
                    fd,
                    libc::SOL_TCP,
                    libc::TCP_QUICKACK,
                    &quickack as *const _ as *const libc::c_void,
                    std::mem::size_of_val(&quickack) as libc::socklen_t,
                );

                // SO_BUSY_POLL - enable busy polling for lower latency (50 microseconds)
                let busy_poll: libc::c_int = 50;
                libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    libc::SO_BUSY_POLL,
                    &busy_poll as *const _ as *const libc::c_void,
                    std::mem::size_of_val(&busy_poll) as libc::socklen_t,
                );
            }

            tracing::debug!("TCP low-latency optimizations enabled (TCP_QUICKACK, SO_BUSY_POLL)");
        }

        Ok(())
    }

    /// Drain the submit queue, sending errors on all oneshot senders.
    /// Called when the writer task exits to prevent orphaned callers waiting
    /// forever on requests that were never processed.
    ///
    /// NOTE: response_queue is intentionally NOT drained here. Items in
    /// response_queue are for requests already flushed to the wire -- the
    /// reader may still deliver their responses. If the reader also exits,
    /// the remaining oneshot senders are dropped when the TcpConnection is
    /// cleaned up, and callers receive a RecvError caught by the outer timeout.
    fn drain_pending(submit_queue: &SegQueue<PendingRequest>) {
        while let Some(req) = submit_queue.pop() {
            let _ = req
                .response_tx
                .send(Err(anyhow::anyhow!("Connection closed")));
        }
    }

    /// Drain committed response waiters when the reader determines that no more
    /// responses can ever arrive on this connection.
    fn drain_response_waiters(
        response_queue: &SegQueue<oneshot::Sender<Result<Bytes>>>,
        err_msg: impl Into<String>,
    ) {
        let err_msg = err_msg.into();
        while let Some(tx) = response_queue.pop() {
            let _ = tx.send(Err(anyhow::anyhow!("{}", err_msg)));
        }
    }

    /// Writer task: drains SegQueue into header/body chunks, then writes them
    /// with vectored IO. This preserves large request payloads as `Bytes` rather
    /// than copying each body into a flattened batch buffer.
    ///
    /// Small header chunks are coalesced, large payload chunks stay as `Bytes`,
    /// and each drain is bounded by queued bytes before polling
    /// the socket. The protocol wire format is unchanged: each request is still
    /// `[header][payload]`.
    ///
    /// Flush-boundary tracking: response_txs are held locally during the write
    /// phase and only pushed to response_queue after the batch write succeeds.
    /// - On write error, callers in the current batch get immediate errors
    ///   (not "Connection closed" via drain_pending)
    /// - Previously written batches stay in response_queue for the reader to
    ///   deliver -- they are NOT erroneously killed by drain_pending
    /// - If a response races back before waiters are queued, the reader's
    ///   existing spin-wait covers that small handoff window
    async fn writer_task(
        mut write_half: BoxWrite,
        submit_queue: Arc<SegQueue<PendingRequest>>,
        response_queue: Arc<SegQueue<oneshot::Sender<Result<Bytes>>>>,
        notify: Arc<tokio::sync::Notify>,
        healthy: Arc<AtomicBool>,
        closed: Arc<AtomicBool>,
    ) -> Result<()> {
        // Hoisted outside the loop to reuse allocations across drain cycles.
        let mut write_buf = TcpWriteBuffer::new();
        let mut response_batch: Vec<oneshot::Sender<Result<Bytes>>> = Vec::with_capacity(64);
        let trace = latency_trace_enabled();

        // Latency instrumentation accumulators
        let mut batch_count: u64 = 0;
        let mut total_batch_size: u64 = 0;
        let mut total_batch_write_ns: u64 = 0;
        let mut last_report = std::time::Instant::now();

        let result: Result<()> = async {
            loop {
                // Adaptive spin: try queue before falling back to async Notify
                let mut spins: u32 = 0;
                while submit_queue.is_empty() {
                    // Check if reader has exited
                    if !healthy.load(Ordering::Relaxed) {
                        return Err(anyhow::anyhow!("Reader exited, writer stopping"));
                    }
                    spins += 1;
                    if spins >= WRITER_SPIN_LIMIT {
                        notify.notified().await;
                        break;
                    }
                    std::hint::spin_loop();
                }

                // Drain a byte-bounded batch: avoid one unbounded
                // all-available-request drain, but always
                // accept at least one request even if it exceeds the soft limit.
                write_buf.clear();
                response_batch.clear();
                let mut count = 0usize;
                while let Some(req) = submit_queue.pop() {
                    count += 1;
                    write_buf.push_frame(req.frame);
                    response_batch.push(req.response_tx);
                    if write_buf.is_full() {
                        break;
                    }
                }

                if count == 0 {
                    continue; // spurious wakeup
                }

                // Phase 1: write request chunks without flattening payload bodies.
                // response_txs stay local — they are NOT in response_queue yet.
                let write_start = if trace {
                    Some(std::time::Instant::now())
                } else {
                    None
                };

                let bytes_to_write = write_buf.queued_len();
                if let Err(e) = write_buf.write_all(&mut write_half).await {
                    // Data may be partially on the wire — the connection is in an
                    // unrecoverable state (broken framing). Fail the entire batch,
                    // clear the write buffer defensively so stale data can never be
                    // re-sent if reconnect-and-retry is ever added, then exit.
                    write_buf.clear();
                    let err_msg = format!("Write failed: {}", e);
                    for tx in response_batch.drain(..) {
                        let _ = tx.send(Err(anyhow::anyhow!("{}", err_msg)));
                    }
                    return Err(e.into());
                }
                // Flush after the batch write. `write_half` may be a tokio-rustls
                // TLS stream, whose `poll_write` copies plaintext into the session
                // buffer and can return Ready(Ok(n)) with encrypted records still
                // buffered when the socket would block; without this flush the batch
                // can stall under write back-pressure until the next request is
                // written, hanging its callers until the request timeout. For a
                // plaintext TCP write half this is a no-op.
                if let Err(e) = write_half.flush().await {
                    write_buf.clear();
                    let err_msg = format!("Flush failed: {}", e);
                    for tx in response_batch.drain(..) {
                        let _ = tx.send(Err(anyhow::anyhow!("{}", err_msg)));
                    }
                    return Err(e.into());
                }
                TCP_BYTES_SENT_TOTAL.inc_by(bytes_to_write as f64);
                debug_assert!(write_buf.is_empty());

                // Phase 3: write_all + flush succeeded — data is committed to the
                // wire. NOW push response_txs to response_queue so the reader can
                // match them with incoming responses.
                for tx in response_batch.drain(..) {
                    response_queue.push(tx);
                }

                // Check if reader has exited (e.g., peer closed connection).
                // Kernel buffering may let writes succeed after peer close,
                // but the reader won't deliver responses — exit now.
                if !healthy.load(Ordering::Relaxed) {
                    return Err(anyhow::anyhow!("Reader exited, writer stopping"));
                }

                // Latency instrumentation
                if trace {
                    if let Some(start) = write_start {
                        total_batch_write_ns += start.elapsed().as_nanos() as u64;
                    }
                    batch_count += 1;
                    total_batch_size += count as u64;

                    if last_report.elapsed() >= Duration::from_secs(5) {
                        let avg_batch = total_batch_size.checked_div(batch_count).unwrap_or(0);
                        let avg_write_ns =
                            total_batch_write_ns.checked_div(batch_count).unwrap_or(0);
                        tracing::info!(
                            batches = batch_count,
                            avg_batch_size = avg_batch,
                            avg_batch_write_ns = avg_write_ns,
                            "TCP writer instrumentation summary"
                        );
                        batch_count = 0;
                        total_batch_size = 0;
                        total_batch_write_ns = 0;
                        last_report = std::time::Instant::now();
                    }
                }
            }
        }
        .await;

        // On exit, drain only the submit_queue (unprocessed requests).
        // response_queue items are for committed (flushed) data — the reader
        // may still deliver their responses. If it can't, the oneshot senders
        // drop when TcpConnection is cleaned up and callers get RecvError.
        healthy.store(false, Ordering::Relaxed);
        // Signal closed BEFORE drain so any concurrent sender that enqueues
        // between this drain and the end of the function will see closed=true
        // in its post-enqueue double-check and call drain_pending itself.
        // Without this, the window between drain_pending and the error handler's
        // closed.store(true) in the spawned wrapper leaves late enqueues stranded.
        closed.store(true, Ordering::Release);
        Self::drain_pending(&submit_queue);

        result
    }

    /// Reader task: reads responses using framed codec, pops response_tx from SegQueue.
    ///
    /// On exit (clean close or error), sets `healthy=false` and wakes the writer
    /// via `writer_notify` so it can detect reader death and drain pending callers.
    async fn reader_task(
        read_half: BoxRead,
        response_queue: Arc<SegQueue<oneshot::Sender<Result<Bytes>>>>,
        healthy: Arc<AtomicBool>,
        writer_notify: Arc<tokio::sync::Notify>,
        responses_read: Arc<AtomicU64>,
    ) -> Result<()> {
        use crate::codec::TcpResponseCodec;

        let max_message_size = get_tcp_max_message_size();
        let codec = TcpResponseCodec::new(Some(max_message_size));
        let mut framed = FramedRead::new(read_half, codec);

        while let Some(result) = framed.next().await {
            if result.is_ok() {
                responses_read.fetch_add(1, Ordering::Relaxed);
            }
            // Spin briefly if response_queue is empty (writer hasn't pushed yet)
            let tx = loop {
                if let Some(tx) = response_queue.pop() {
                    break tx;
                }
                // If the connection is already unhealthy (writer failed), stop spinning
                if !healthy.load(Ordering::Relaxed) {
                    return Err(anyhow::anyhow!("Connection unhealthy, reader exiting"));
                }
                tokio::task::yield_now().await;
            };

            match result {
                Ok(response_msg) => {
                    // A read error is terminal even if the caller has already canceled.
                    if response_msg.data.starts_with(b"Read error:") {
                        healthy.store(false, Ordering::Relaxed);
                        writer_notify.notify_one();
                    }
                    let _ = tx.send(Ok(response_msg.data));
                }
                Err(e) => {
                    let err_msg = format!("Failed to decode response: {}", e);
                    let _ = tx.send(Err(anyhow::anyhow!("{}", err_msg)));
                    healthy.store(false, Ordering::Relaxed);
                    Self::drain_response_waiters(
                        &response_queue,
                        format!("Connection closed after decode failure: {}", e),
                    );
                    // Wake writer so it can detect unhealthy and exit
                    writer_notify.notify_one();
                    return Err(anyhow::anyhow!("Failed to decode response"));
                }
            }
        }

        // Connection closed by peer — mark unhealthy so the writer task
        // detects reader death and drains pending callers.
        healthy.store(false, Ordering::Relaxed);
        Self::drain_response_waiters(
            &response_queue,
            "Connection closed before response was received",
        );
        // Wake writer from Notify.await so it can check healthy and exit
        writer_notify.notify_one();
        Ok(())
    }

    /// Send an already-validated request.
    async fn send_request_message(&self, request: TcpRequestMessage) -> Result<Bytes> {
        if !self.healthy.load(Ordering::Relaxed) {
            anyhow::bail!("Connection unhealthy (tasks failed)");
        }
        if self.closed.load(Ordering::Acquire) {
            anyhow::bail!("Connection closed (writer exited)");
        }

        let trace = latency_trace_enabled();
        let e2e_start = if trace {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Bounded admission keeps queued and in-flight frames at or below
        // channel_buffer. The permit is released on every return, error, and
        // cancellation path.
        let _permit = self
            .admission
            .acquire()
            .await
            .map_err(|_| anyhow::anyhow!("Connection closed (admission gate shut)"))?;

        // Header serialization stays inside the admission bound. The payload
        // remains in its original Bytes allocation.
        let frame = request.into_frame().map_err(invalid_request_error)?;

        let (response_tx, response_rx) = oneshot::channel();

        // Re-check health: the connection may have gone unhealthy while we
        // were waiting for a permit.  Fail fast so the caller can retry on a
        // fresh connection rather than pushing to a dead submit_queue.
        if !self.healthy.load(Ordering::Relaxed) {
            anyhow::bail!("Connection unhealthy (tasks failed)");
        }
        if self.closed.load(Ordering::Acquire) {
            anyhow::bail!("Connection closed (writer exited)");
        }

        // Increment inflight and attach a RAII guard that decrements it on ALL
        // exit paths: normal return, `?` propagation, tokio::time::timeout
        // cancellation, or any other future drop.  Without the guard a timeout
        // drops the future at response_rx.await and fetch_sub is never reached,
        // permanently inflating the counter and poisoning available_capacity().
        // Release: symmetric with the Release in InflightGuard::drop so that
        // Acquire loads in available_capacity() see a consistent value.
        self.inflight.fetch_add(1, Ordering::Release);
        let _inflight_guard = InflightGuard(self.inflight.clone());

        // Lock-free submit: ~20-40ns
        self.submit_queue
            .push(PendingRequest { frame, response_tx });

        #[cfg(test)]
        if let Some(barrier) = &self.post_enqueue_barrier {
            barrier.wait().await;
            barrier.wait().await;
        }

        // If the writer has already entered terminal cleanup, fail the just-enqueued request
        // promptly instead of waiting for the outer request timeout.
        if self.closed.load(Ordering::Acquire) {
            Self::drain_pending(&self.submit_queue);
        } else {
            // Wake writer if it was sleeping
            self.writer_notify.notify_one();
            // The writer may close between the first check and notify. Drain once more so
            // late enqueues do not get stranded past the final writer drain pass.
            if self.closed.load(Ordering::Acquire) {
                Self::drain_pending(&self.submit_queue);
            }
        }

        // Await response. On timeout the enclosing future is dropped here:
        // `_inflight_guard` drops → fetch_sub(Release) runs automatically.
        // `_permit` drops     → semaphore slot is released automatically.
        let result = response_rx
            .await
            .map_err(|_| anyhow::anyhow!("Reader task closed"))?;

        if trace && let Some(start) = e2e_start {
            let e2e_ns = start.elapsed().as_nanos() as u64;
            tracing::trace!(e2e_ns = e2e_ns, "TCP request e2e latency");
        }

        result
    }

    #[cfg(test)]
    async fn send_request(&self, payload: Bytes, headers: &Headers) -> Result<Bytes> {
        let request = prepare_request(payload, headers.clone(), get_tcp_max_message_size())?;
        self.send_request_message(request).await
    }

    /// Whether the pool may hand this connection out for new requests
    fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Relaxed) && !self.retired.load(Ordering::Relaxed)
    }

    /// Available capacity (advisory, for cold path growth heuristic)
    fn available_capacity(&self) -> usize {
        // Acquire: pairs with Release in fetch_add/InflightGuard::drop so we
        // observe the most recently committed inflight value from any thread.
        let inflight = self.inflight.load(Ordering::Acquire) as usize;
        self.channel_buffer.saturating_sub(inflight)
    }
}

fn cannot_connect_error(addr: SocketAddr, error: anyhow::Error) -> anyhow::Error {
    let cause = dynamo_error::DynamoError::from(
        error.into_boxed_dyn_error() as Box<dyn std::error::Error + 'static>
    );
    anyhow::anyhow!(
        dynamo_error::DynamoError::builder()
            .error_type(dynamo_error::ErrorType::CannotConnect)
            .message(format!("TCP connection to {addr} failed"))
            .cause(cause)
            .build()
    )
}

pub fn max_message_size_error(cause: io::Error) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::PayloadTooLarge)
        .message(MAX_MESSAGE_SIZE_USER_MESSAGE)
        .public_message(MAX_MESSAGE_SIZE_USER_MESSAGE)
        .cause(cause)
        .build()
}

fn validate_request_frame_size(frame_len: usize, max_message_size: usize) -> Result<()> {
    check_tcp_request_max_message_size(frame_len, max_message_size)
        .map_err(max_message_size_error)?;
    Ok(())
}

fn invalid_request_error(cause: std::io::Error) -> anyhow::Error {
    anyhow::anyhow!(
        DynamoError::builder()
            .error_type(ErrorType::InvalidArgument)
            .message(INVALID_REQUEST_USER_MESSAGE)
            .cause(cause)
            .build()
    )
}

fn prepare_request(
    payload: Bytes,
    headers: Headers,
    max_message_size: usize,
) -> Result<TcpRequestMessage> {
    let endpoint_path = headers
        .get("x-endpoint-path")
        .ok_or_else(|| {
            invalid_request_error(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Missing x-endpoint-path header for TCP request",
            ))
        })?
        .to_string();
    let request = TcpRequestMessage::with_headers(endpoint_path, headers, payload);
    let encoded_len = request.encoded_len().map_err(invalid_request_error)?;
    validate_request_frame_size(encoded_len, max_message_size)?;
    Ok(request)
}

/// Per-host connection pool with LRU lifecycle and ArcSwap-based snapshot.
///
/// Hot path: `ArcSwap::load()` + atomic round-robin (~40ns total, fully lock-free).
/// Cold path: LRU prune/insert + ArcSwap store (only on startup or failure).
struct HostPool {
    /// Lock-free snapshot for the hot path (rebuilt on cold path changes)
    snapshot: arc_swap::ArcSwap<Vec<Arc<TcpConnection>>>,
    /// LRU cache for lifecycle management (eviction, pruning)
    lru: parking_lot::Mutex<LruCache<u64, Arc<TcpConnection>>>,
    /// Atomic round-robin counter for connection selection
    counter: AtomicU64,
    /// Monotonic ID generator for LRU keys
    next_id: AtomicU64,
    /// CAS gate to prevent thundering-herd connect storms
    connecting: AtomicBool,
    /// Wake CAS losers when a connect attempt completes (success or failure)
    connect_notify: tokio::sync::Notify,
    /// Completed dials to `addr` (upper bits) and whether the latest one failed
    /// (`DIAL_FAILED` bit). CAS losers never dial, so on retry exhaustion a dial
    /// that failed during their retries tells an unreachable address apart from
    /// local contention, which must not quarantine a healthy worker.
    dial_outcome: AtomicU64,
    /// Maximum connections for this host
    max_connections: usize,
    /// Target address
    addr: SocketAddr,
    /// Connect timeout
    connect_timeout: Duration,
    /// Channel buffer size for new connections
    channel_buffer: usize,
    /// Timestamp of last use (unix millis) for idle cleanup
    last_used_ms: AtomicU64,
}

impl HostPool {
    fn new(addr: SocketAddr, config: &TcpRequestConfig) -> Self {
        let cap = NonZeroUsize::new(config.pool_size).unwrap_or(NonZeroUsize::new(1).unwrap());
        Self {
            snapshot: arc_swap::ArcSwap::from_pointee(Vec::new()),
            lru: parking_lot::Mutex::new(LruCache::new(cap)),
            counter: AtomicU64::new(0),
            next_id: AtomicU64::new(0),
            connecting: AtomicBool::new(false),
            connect_notify: tokio::sync::Notify::new(),
            dial_outcome: AtomicU64::new(0),
            max_connections: config.pool_size,
            addr,
            connect_timeout: config.connect_timeout,
            channel_buffer: config.channel_buffer,
            last_used_ms: AtomicU64::new(current_time_ms()),
        }
    }

    /// Get a connection, using the hot path (ArcSwap load + atomic RR) when possible.
    async fn get_connection(
        &self,
        connect_limiter: &tokio::sync::Semaphore,
    ) -> Result<Arc<TcpConnection>> {
        // === HOT PATH: ArcSwap load + atomic round-robin (fully lock-free) ===
        {
            let guard = self.snapshot.load();
            let conns = &**guard;
            let len = conns.len();
            if len > 0 {
                let start = self.counter.fetch_add(1, Ordering::Relaxed) as usize;

                // First pass: find a healthy connection with available capacity
                for i in 0..len {
                    let idx = (start + i) % len;
                    let conn = &conns[idx];
                    if conn.is_healthy() && conn.available_capacity() > 0 {
                        return Ok(conn.clone());
                    }
                }

                // All healthy connections are saturated.
                // If pool is at max, return a saturated healthy connection (SegQueue backpressure handles it).
                // If pool can still grow, fall through to cold path to add capacity.
                if len >= self.max_connections {
                    for i in 0..len {
                        let idx = (start + i) % len;
                        if conns[idx].is_healthy() {
                            return Ok(conns[idx].clone());
                        }
                    }
                }
                // Fall through: all unhealthy OR all saturated and below max_connections
            }
        }

        // === COLD PATH ===
        self.ensure_capacity_or_heal(connect_limiter).await
    }

    /// Determine if the pool should grow
    fn should_grow(healthy: &[Arc<TcpConnection>], max_connections: usize) -> bool {
        if healthy.is_empty() {
            return true;
        }
        if healthy.len() >= max_connections {
            return false;
        }
        // Grow when every healthy connection's channel is fully saturated
        healthy.iter().all(|c| c.available_capacity() == 0)
    }

    /// Cold path: prune unhealthy connections, optionally grow, rebuild snapshot.
    async fn ensure_capacity_or_heal(
        &self,
        connect_limiter: &tokio::sync::Semaphore,
    ) -> Result<Arc<TcpConnection>> {
        // --- Phase A: lock LRU, prune, decide, build snapshot, unlock ---
        let need_connect = {
            let mut lru = self.lru.lock();

            // Prune unhealthy (evicted Arcs stay alive for in-flight holders)
            let dead: Vec<u64> = lru
                .iter()
                .filter(|(_, c)| !c.is_healthy())
                .map(|(&k, _)| k)
                .collect();
            for k in dead {
                lru.pop(&k);
            }

            let snap = self.publish_snapshot(&lru);
            Self::should_grow(&snap, self.max_connections)
        };
        // LRU lock released here

        // Re-check the snapshot for a usable connection. When need_connect
        // is true, require available_capacity() > 0 to avoid returning a
        // saturated connection and defeating pool growth. This is consistent
        // with the hot-path check and the retry check in Phase B.
        {
            let guard = self.snapshot.load();
            let conns = &**guard;
            if !conns.is_empty() {
                let start = self.counter.fetch_add(1, Ordering::Relaxed) as usize;
                for i in 0..conns.len() {
                    let idx = (start + i) % conns.len();
                    let conn = &conns[idx];
                    if conn.is_healthy() && (!need_connect || conn.available_capacity() > 0) {
                        return Ok(conn.clone());
                    }
                }
            }
        }

        // Without need_connect, every connection above was retired or failed since the
        // LRU was read, so there is room to dial.

        // --- Phase B: connect (no locks held, CAS gate prevents stampede) ---
        let dials_before = self.dial_outcome.load(Ordering::Acquire);
        // Bounded retry loop instead of recursion
        for retry in 0..MAX_CONNECT_RETRIES {
            if self
                .connecting
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                // Won the CAS gate. Guard resets it (and wakes waiters) on ALL
                // exit paths — normal return, ?, and future cancellation.
                let _connecting_guard = ConnectingGuard {
                    connecting: &self.connecting,
                    notify: &self.connect_notify,
                };

                // Acquire global connect permit to limit total connect bursts.
                // If this await is cancelled, _connecting_guard drops and
                // resets the gate — no manual cleanup needed.
                let _permit = connect_limiter
                    .acquire()
                    .await
                    .map_err(|_| anyhow::anyhow!("Global connect limiter closed"))?;

                let connect_result =
                    TcpConnection::connect(self.addr, self.connect_timeout, self.channel_buffer)
                        .await;

                // Record the outcome before opening the gate so a waiter that
                // exhausts its retries right after sees this dial's result.
                // Local TLS setup and socket configuration errors say nothing
                // about whether the worker is reachable.
                if connect_result.is_ok()
                    || connect_result.as_ref().is_err_and(|e| {
                        match_error_chain(e.as_ref(), &[ErrorType::CannotConnect], &[])
                    })
                {
                    self.record_dial(connect_result.is_err());
                }
                self.connecting.store(false, Ordering::Release);

                match connect_result {
                    Ok(stream) => {
                        let new_conn = Arc::new(stream);

                        // --- Phase C: lock LRU, insert, rebuild snapshot, unlock ---
                        {
                            let mut lru = self.lru.lock();

                            // Re-prune (may have changed during connect)
                            let dead: Vec<u64> = lru
                                .iter()
                                .filter(|(_, c)| !c.is_healthy())
                                .map(|(&k, _)| k)
                                .collect();
                            for k in dead {
                                lru.pop(&k);
                            }

                            let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                            lru.put(id, new_conn.clone());

                            self.publish_snapshot(&lru);
                        }

                        self.connect_notify.notify_waiters();
                        return Ok(new_conn);
                    }
                    Err(e) => {
                        self.connect_notify.notify_waiters();
                        return Err(e);
                    }
                }
            }

            // Another task is connecting. Wait for it to finish (or timeout).
            let _ =
                tokio::time::timeout(self.connect_timeout, self.connect_notify.notified()).await;

            // Try hot path again after yield
            let guard = self.snapshot.load();
            let conns = &**guard;
            let len = conns.len();
            if len > 0 {
                let start = self.counter.fetch_add(1, Ordering::Relaxed) as usize;
                for i in 0..len {
                    let idx = (start + i) % len;
                    if conns[idx].is_healthy() && conns[idx].available_capacity() > 0 {
                        return Ok(conns[idx].clone());
                    }
                }
                // Accept saturated if at max
                if len >= self.max_connections {
                    for i in 0..len {
                        let idx = (start + i) % len;
                        if conns[idx].is_healthy() {
                            return Ok(conns[idx].clone());
                        }
                    }
                }
            }
            drop(guard);

            tracing::trace!(
                "TCP pool connect retry {}/{} for {}",
                retry + 1,
                MAX_CONNECT_RETRIES,
                self.addr
            );
        }

        // All connect attempts failed. Fall back to any healthy connection
        // (even if saturated) rather than dropping the request — SegQueue
        // backpressure handles overload gracefully.
        {
            let guard = self.snapshot.load();
            let conns = &**guard;
            let len = conns.len();
            if len > 0 {
                let start = self.counter.fetch_add(1, Ordering::Relaxed) as usize;
                for i in 0..len {
                    let idx = (start + i) % len;
                    if conns[idx].is_healthy() {
                        return Ok(conns[idx].clone());
                    }
                }
            }
        }

        let cause = anyhow::anyhow!(
            "No healthy TCP connection to {} after {} connect retries",
            self.addr,
            MAX_CONNECT_RETRIES
        );
        if self.failed_dial_since(dials_before) {
            return Err(cannot_connect_error(self.addr, cause));
        }
        Err(anyhow::anyhow!(
            DynamoError::builder()
                .error_type(ErrorType::Unavailable)
                .message(cause.to_string())
                .build()
        ))
    }

    /// Take a silent connection out of the pool. It closes once its last in-flight
    /// request is done, which also frees the frames of abandoned requests.
    fn retire(&self, conn: &Arc<TcpConnection>) {
        if conn.retired.swap(true, Ordering::Relaxed) {
            return;
        }
        let mut lru = self.lru.lock();
        let id = lru
            .iter()
            .find(|(_, c)| Arc::ptr_eq(c, conn))
            .map(|(&id, _)| id);
        if let Some(id) = id {
            lru.pop(&id);
            self.publish_snapshot(&lru);
        }
    }

    /// Called with the LRU locked, so that an older snapshot cannot replace a newer one
    /// and keep a retired connection open.
    fn publish_snapshot(
        &self,
        lru: &LruCache<u64, Arc<TcpConnection>>,
    ) -> Arc<Vec<Arc<TcpConnection>>> {
        let snap = Arc::new(lru.iter().map(|(_, c)| c.clone()).collect());
        self.snapshot.store(Arc::clone(&snap));
        snap
    }

    fn record_dial(&self, failed: bool) {
        let _ = self
            .dial_outcome
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |outcome| {
                Some((((outcome >> 1) + 1) << 1) | if failed { DIAL_FAILED } else { 0 })
            });
    }

    /// Whether a dial completed after `dials_before` was read and the latest
    /// dial failed.
    fn failed_dial_since(&self, dials_before: u64) -> bool {
        let outcome = self.dial_outcome.load(Ordering::Acquire);
        outcome >> 1 != dials_before >> 1 && outcome & DIAL_FAILED != 0
    }
}

/// Get current time in milliseconds since epoch
fn current_time_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Connection pool with LRU lifecycle and shared Arc connections.
///
/// Uses DashMap for per-host pools and a global Semaphore to limit
/// aggregate connect bursts across many cold hosts.
struct TcpConnectionPool {
    hosts: DashMap<SocketAddr, Arc<HostPool>>,
    config: TcpRequestConfig,
    /// Global connect concurrency limiter (caps aggregate connect bursts)
    connect_limiter: Arc<tokio::sync::Semaphore>,
    /// Idle host TTL for cleanup
    host_idle_ttl_ms: u64,
}

impl TcpConnectionPool {
    fn new(config: TcpRequestConfig) -> Self {
        let global_limit = std::env::var("DYN_TCP_GLOBAL_CONNECT_LIMIT")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_GLOBAL_CONNECT_LIMIT);

        let host_idle_ttl_secs = std::env::var("DYN_TCP_HOST_IDLE_TTL_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(DEFAULT_HOST_IDLE_TTL_SECS);

        Self {
            hosts: DashMap::new(),
            config,
            connect_limiter: Arc::new(tokio::sync::Semaphore::new(global_limit)),
            host_idle_ttl_ms: host_idle_ttl_secs * 1000,
        }
    }

    /// Get a connection from the pool or create a new one.
    /// Hot path: DashMap shard read lock → ArcSwap load → atomic RR.
    async fn get_connection(&self, addr: SocketAddr) -> Result<Arc<TcpConnection>> {
        // Fast: clone the Arc out of the DashMap guard so the shard lock is
        // released before any `.await` (DashMap guards are !Send and holding
        // them across await points blocks other shard operations).
        if let Some(host) = self.hosts.get(&addr).map(|entry| Arc::clone(&*entry)) {
            host.last_used_ms
                .store(current_time_ms(), Ordering::Relaxed);
            return host.get_connection(&self.connect_limiter).await;
        }

        // Slow: first request to this host
        let host = self
            .hosts
            .entry(addr)
            .or_insert_with(|| Arc::new(HostPool::new(addr, &self.config)))
            .clone();

        host.last_used_ms
            .store(current_time_ms(), Ordering::Relaxed);
        host.get_connection(&self.connect_limiter).await
    }

    /// Eagerly establish one TCP connection to the given address.
    ///
    /// Creates a `HostPool` entry (if absent) and opens a single connection
    /// through the normal cold path so the global `connect_limiter` is respected.
    /// Failures are logged but never propagated — the lazy cold path remains
    /// as fallback.
    async fn warmup(&self, addr: SocketAddr) {
        let host = self
            .hosts
            .entry(addr)
            .or_insert_with(|| Arc::new(HostPool::new(addr, &self.config)))
            .clone();
        host.last_used_ms
            .store(current_time_ms(), Ordering::Relaxed);
        match host.get_connection(&self.connect_limiter).await {
            Ok(_) => tracing::debug!("TCP warmup: pre-connected to {}", addr),
            Err(e) => {
                tracing::warn!("TCP warmup: failed to pre-connect to {}: {}", addr, e)
            }
        }
    }

    /// Background task that watches the instance discovery channel and
    /// eagerly warms one TCP connection for each newly-discovered TCP backend.
    ///
    /// Uses a diff-based approach: tracks a `HashSet<SocketAddr>` of known
    /// addresses, only warms truly new ones.
    fn start_warmup_watcher(
        self: &Arc<Self>,
        mut instance_rx: tokio::sync::watch::Receiver<Vec<crate::request::Instance>>,
        cancel_token: tokio_util::sync::CancellationToken,
    ) {
        let pool = Arc::clone(self);
        tokio::spawn(async move {
            let mut known_addrs = std::collections::HashSet::<SocketAddr>::new();

            // Seed from current value so we don't re-warm existing backends
            {
                let instances = instance_rx.borrow_and_update();
                for inst in instances.iter() {
                    if let crate::request::TransportType::Tcp(ref addr_str) = inst.transport
                        && let Ok((sock, _)) = TcpRequestClient::parse_address(addr_str)
                    {
                        known_addrs.insert(sock);
                    }
                }
            }

            loop {
                tokio::select! {
                    _ = cancel_token.cancelled() => {
                        tracing::debug!("TCP warmup watcher cancelled");
                        break;
                    }
                    result = instance_rx.changed() => {
                        if result.is_err() {
                            tracing::debug!("TCP warmup watcher: instance channel closed");
                            break;
                        }

                        let instances = instance_rx.borrow_and_update().clone();
                        let mut current_addrs = std::collections::HashSet::<SocketAddr>::new();

                        for inst in &instances {
                            if let crate::request::TransportType::Tcp(ref addr_str) = inst.transport
                                && let Ok((sock, _)) = TcpRequestClient::parse_address(addr_str)
                            {
                                current_addrs.insert(sock);
                                if !known_addrs.contains(&sock) {
                                    let pool = Arc::clone(&pool);
                                    tokio::spawn(async move {
                                        pool.warmup(sock).await;
                                    });
                                }
                            }
                        }

                        known_addrs = current_addrs;
                    }
                }
            }
        });
    }

    /// Opportunistic cleanup of idle host pools.
    /// Called periodically by the background maintenance task; not on the hot path.
    fn cleanup_idle_hosts(&self) {
        let now = current_time_ms();
        let ttl = self.host_idle_ttl_ms;

        let stale: Vec<SocketAddr> = self
            .hosts
            .iter()
            .filter(|entry| {
                let last = entry.value().last_used_ms.load(Ordering::Relaxed);
                if now.saturating_sub(last) <= ttl {
                    return false;
                }
                // Don't evict hosts that still have in-flight requests --
                // a long-running request with no new checkouts would look
                // idle but killing it would fail legitimate work.
                let snap = entry.value().snapshot.load();
                !snap.iter().any(|c| c.inflight.load(Ordering::Acquire) > 0)
            })
            .map(|entry| *entry.key())
            .collect();

        for addr in stale {
            tracing::debug!("Removing idle TCP host pool for {}", addr);
            if let Some((_, host)) = self.hosts.remove(&addr) {
                // Shut down connections: mark unhealthy, wake writers so they
                // exit and drain pending callers, and abort readers since they
                // may be blocked in framed.next().await on a quiet peer and
                // would otherwise hold the socket FD indefinitely.
                let snap = host.snapshot.load();
                for conn in snap.iter() {
                    conn.healthy.store(false, Ordering::Relaxed);
                    // Unblock callers waiting on the admission semaphore so
                    // they fail fast via the post-acquire health re-check,
                    // rather than waiting for drain_pending to free permits.
                    conn.admission.close();
                    conn.writer_notify.notify_one();
                    conn.reader_handle.abort();
                }
            }
        }
    }

    /// Count active and idle connections across all host pools.
    /// Active = healthy with inflight > 0, idle = healthy with inflight == 0.
    fn connection_counts(&self) -> (usize, usize) {
        let mut active = 0usize;
        let mut idle = 0usize;
        for entry in self.hosts.iter() {
            let snap = entry.value().snapshot.load();
            for conn in snap.iter() {
                if conn.is_healthy() {
                    if conn.inflight.load(Ordering::Acquire) > 0 {
                        active += 1;
                    } else {
                        idle += 1;
                    }
                }
            }
        }
        (active, idle)
    }

    /// Spawn a background task that periodically cleans up idle host pools.
    ///
    /// Uses a `Weak` reference so the task automatically stops when the
    /// `TcpConnectionPool` is dropped (no explicit cancellation needed).
    /// The cleanup interval is half the idle TTL so hosts are reaped
    /// reasonably promptly after expiry.
    fn start_idle_cleanup(self: &Arc<Self>) {
        // Only spawn when a tokio runtime is available. In production this is
        // always the case (clients are created from async contexts), but sync
        // unit tests construct TcpRequestClient without a runtime.
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::debug!("No tokio runtime available; idle host cleanup disabled");
            return;
        };
        let pool = Arc::downgrade(self);
        // Floor at 30s to prevent busy-loop if DYN_TCP_HOST_IDLE_TTL_SECS=0
        let interval = Duration::from_millis((self.host_idle_ttl_ms / 2).max(30_000));
        handle.spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                match pool.upgrade() {
                    Some(pool) => pool.cleanup_idle_hosts(),
                    None => break,
                }
            }
        });
    }
}

/// TCP request plane client
pub struct TcpRequestClient {
    pool: Arc<TcpConnectionPool>,
    config: TcpRequestConfig,
    max_message_size: usize,
    stats: Arc<TcpClientStats>,
}

struct TcpClientStats {
    requests_sent: AtomicU64,
    responses_received: AtomicU64,
    errors: AtomicU64,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
}

impl TcpRequestClient {
    /// Create a new TCP request client with default configuration
    pub fn new() -> Result<Self> {
        Self::with_config(TcpRequestConfig::default())
    }

    /// Create a new TCP request client with custom configuration
    pub fn with_config(config: TcpRequestConfig) -> Result<Self> {
        let pool = Arc::new(TcpConnectionPool::new(config.clone()));
        pool.start_idle_cleanup();
        Ok(Self {
            pool,
            config,
            max_message_size: get_tcp_max_message_size(),
            stats: Arc::new(TcpClientStats {
                requests_sent: AtomicU64::new(0),
                responses_received: AtomicU64::new(0),
                errors: AtomicU64::new(0),
                bytes_sent: AtomicU64::new(0),
                bytes_received: AtomicU64::new(0),
            }),
        })
    }

    /// Create from environment configuration
    pub fn from_env() -> Result<Self> {
        Self::with_config(TcpRequestConfig::from_env())
    }

    /// Start a background task that eagerly warms TCP connections for
    /// newly-discovered backends.
    ///
    /// Delegates to `TcpConnectionPool::start_warmup_watcher`.
    pub fn start_warmup(
        &self,
        instance_rx: tokio::sync::watch::Receiver<Vec<crate::request::Instance>>,
        cancel_token: tokio_util::sync::CancellationToken,
    ) {
        self.pool.start_warmup_watcher(instance_rx, cancel_token);
    }

    /// Parse TCP address from string
    /// Supports formats: "host:port" or "tcp://host:port" or "host:port/endpoint_name"
    /// Returns (SocketAddr, Option<endpoint_name>)
    pub fn parse_address(address: &str) -> Result<(SocketAddr, Option<String>)> {
        let addr_str = if let Some(stripped) = address.strip_prefix("tcp://") {
            stripped
        } else {
            address
        };

        // Check if endpoint name is included (format: host:port/endpoint_name)
        if let Some((socket_part, endpoint_name)) = addr_str.split_once('/') {
            let socket_addr = socket_part
                .parse::<SocketAddr>()
                .map_err(|e| anyhow::anyhow!("Invalid TCP address '{}': {}", address, e))?;
            Ok((socket_addr, Some(endpoint_name.to_string())))
        } else {
            let socket_addr = addr_str
                .parse::<SocketAddr>()
                .map_err(|e| anyhow::anyhow!("Invalid TCP address '{}': {}", address, e))?;
            Ok((socket_addr, None))
        }
    }
}

impl Default for TcpRequestClient {
    fn default() -> Self {
        Self::new().expect("Failed to create TCP request client")
    }
}

#[async_trait]
impl RequestPlaneClient for TcpRequestClient {
    async fn send_request(
        &self,
        address: String,
        payload: Bytes,
        mut headers: Headers,
    ) -> Result<Bytes> {
        tracing::debug!("TCP client sending request to address: {}", address);
        let payload_len = payload.len();

        let (addr, endpoint_name) = Self::parse_address(&address)?;

        if let Some(endpoint_name) = endpoint_name {
            headers.insert("x-endpoint-path".to_string(), endpoint_name.clone());
        }

        let request = prepare_request(payload, headers, self.max_message_size).map_err(|e| {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            TCP_ERRORS_TOTAL.inc();
            tracing::warn!(%addr, error = ?e, "TCP request validation failed");
            e
        })?;
        self.stats.requests_sent.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_sent
            .fetch_add(payload_len as u64, Ordering::Relaxed);

        // Get shared connection from pool. A failed dial, and retry exhaustion after one, is
        // `CannotConnect`; other exhaustion is `Unavailable`; other pool errors keep their type.
        let conn = self.pool.get_connection(addr).await.map_err(|e| {
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            TCP_ERRORS_TOTAL.inc();
            tracing::warn!(%addr, error = %format_args!("{e:#}"), "TCP connection unavailable");
            e
        })?;

        let responses_before = conn.responses_read.load(Ordering::Relaxed);
        let result = tokio::time::timeout(
            self.config.request_timeout,
            conn.send_request_message(request),
        )
        .await;

        match result {
            Ok(Ok(response)) => {
                self.stats
                    .responses_received
                    .fetch_add(1, Ordering::Relaxed);
                self.stats
                    .bytes_received
                    .fetch_add(response.len() as u64, Ordering::Relaxed);
                TCP_BYTES_RECEIVED_TOTAL.inc_by(response.len() as f64);
                // conn (Arc) dropped here -- connection stays in pool
                Ok(response)
            }
            Ok(Err(e)) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                TCP_ERRORS_TOTAL.inc();
                tracing::warn!("TCP request failed to {}: {}", addr, e);
                Err(cannot_connect_error(addr, e))
            }
            Err(_) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                TCP_ERRORS_TOTAL.inc();
                tracing::warn!("TCP request timeout to {}", addr);
                // Without a single response in all that time the connection may be dead,
                // so let the next request use another one.
                if conn.responses_read.load(Ordering::Relaxed) == responses_before
                    && let Some(host) = self.pool.hosts.get(&addr)
                {
                    host.retire(&conn);
                }
                Err(anyhow::anyhow!(
                    dynamo_error::DynamoError::builder()
                        .error_type(dynamo_error::ErrorType::ConnectionTimeout)
                        .message(format!("TCP request to {addr} timed out"))
                        .build()
                ))
            }
        }
    }

    fn transport_name(&self) -> &'static str {
        "tcp"
    }

    fn is_healthy(&self) -> bool {
        true // TCP client is always healthy if it was created successfully
    }

    fn start_warmup(
        &self,
        instance_rx: tokio::sync::watch::Receiver<Vec<crate::request::Instance>>,
        cancel_token: tokio_util::sync::CancellationToken,
    ) {
        TcpRequestClient::start_warmup(self, instance_rx, cancel_token);
    }

    fn stats(&self) -> ClientStats {
        let (active, idle) = self.pool.connection_counts();
        ClientStats {
            requests_sent: self.stats.requests_sent.load(Ordering::Relaxed),
            responses_received: self.stats.responses_received.load(Ordering::Relaxed),
            errors: self.stats.errors.load(Ordering::Relaxed),
            bytes_sent: self.stats.bytes_sent.load(Ordering::Relaxed),
            bytes_received: self.stats.bytes_received.load(Ordering::Relaxed),
            active_connections: active,
            idle_connections: idle,
            avg_latency_us: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::ZeroCopyTcpDecoder;
    use dynamo_error::match_error_chain;
    use dynamo_transports::tls_utils::test_certs::{mtls_chain, self_signed_pair};
    use std::pin::Pin;
    use std::sync::atomic::AtomicUsize;
    use std::task::{Context, Poll};
    use tokio::io::{AsyncReadExt, AsyncWrite};
    use tokio::net::{TcpListener, TcpStream};

    // mTLS enforcement: a server built with a client CA must reject a client
    // that presents no certificate and one whose certificate is signed by an
    // untrusted CA. The accepted case is covered by `request_plane_mtls_end_to_end`.
    // Assertions are made server-side because a TLS 1.3 client may finish its
    // flight before observing the server's rejection.
    #[tokio::test]
    async fn request_plane_mtls_rejects_untrusted_clients() {
        let (ca, server_cert, server_key, _client_cert, _client_key) = mtls_chain();
        let server_config = dynamo_transports::tls_utils::server_tls_config(
            server_cert.path(),
            server_key.path(),
            Some(ca.path()),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (no_cert, _) = listener.accept().await.unwrap();
            let no_cert_ok = acceptor.accept(no_cert).await.is_ok();
            let (wrong_ca, _) = listener.accept().await.unwrap();
            let wrong_ca_ok = acceptor.accept(wrong_ca).await.is_ok();
            (no_cert_ok, wrong_ca_ok)
        });

        let sni = rustls::pki_types::ServerName::try_from("localhost").unwrap();

        // No client identity presented.
        let no_identity =
            dynamo_transports::tls_utils::client_tls_config(Some(ca.path()), false, None, None)
                .unwrap();
        let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let _ = tokio_rustls::TlsConnector::from(std::sync::Arc::new(no_identity))
            .connect(sni.clone(), stream)
            .await;

        // Client cert signed by an untrusted (self-signed) CA, not the server's.
        let (wrong_cert, wrong_key) = self_signed_pair();
        let untrusted = dynamo_transports::tls_utils::client_tls_config(
            Some(ca.path()),
            false,
            Some(wrong_cert.path()),
            Some(wrong_key.path()),
        )
        .unwrap();
        let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let _ = tokio_rustls::TlsConnector::from(std::sync::Arc::new(untrusted))
            .connect(sni, stream)
            .await;

        let (no_cert_ok, wrong_ca_ok) = server.await.unwrap();
        assert!(
            !no_cert_ok,
            "server must reject a client that presents no cert"
        );
        assert!(
            !wrong_ca_ok,
            "server must reject a client cert signed by an untrusted CA"
        );
    }

    #[test]
    fn test_tcp_config_default() {
        let config = TcpRequestConfig::default();
        assert_eq!(config.pool_size, DEFAULT_POOL_SIZE);
        assert_eq!(
            config.request_timeout,
            Duration::from_secs(DEFAULT_TCP_REQUEST_TIMEOUT_SECS)
        );
        assert_eq!(config.channel_buffer, REQUEST_CHANNEL_BUFFER);
    }

    #[test]
    fn test_tcp_config_from_env() {
        let config = TcpRequestConfig::from_lookup(|key| {
            match key {
                "DYN_TCP_REQUEST_TIMEOUT" => Some("10"),
                "DYN_TCP_POOL_SIZE" => Some("50"),
                "DYN_TCP_CONNECT_TIMEOUT" => Some("3"),
                "DYN_TCP_CHANNEL_BUFFER" => Some("100"),
                _ => None,
            }
            .map(str::to_string)
        });
        assert_eq!(config.request_timeout, Duration::from_secs(10));
        assert_eq!(config.pool_size, 50);
        assert_eq!(config.connect_timeout, Duration::from_secs(3));
        assert_eq!(config.channel_buffer, 100);
    }

    #[test]
    fn test_parse_address() {
        let (addr1, _) = TcpRequestClient::parse_address("127.0.0.1:8080").unwrap();
        assert_eq!(addr1.port(), 8080);

        let (addr2, _) = TcpRequestClient::parse_address("tcp://127.0.0.1:9090").unwrap();
        assert_eq!(addr2.port(), 9090);

        let (addr3, endpoint) =
            TcpRequestClient::parse_address("127.0.0.1:8080/test_endpoint").unwrap();
        assert_eq!(addr3.port(), 8080);
        assert_eq!(endpoint, Some("test_endpoint".to_string()));

        assert!(TcpRequestClient::parse_address("invalid").is_err());
    }

    #[test]
    fn test_tcp_client_creation() {
        let client = TcpRequestClient::new();
        assert!(client.is_ok());

        let client = client.unwrap();
        assert_eq!(client.transport_name(), "tcp");
        assert!(client.is_healthy());
    }

    #[test]
    fn test_request_frame_size_validation() {
        assert!(validate_request_frame_size(1024, 1024).is_ok());
        let err = validate_request_frame_size(1025, 1024).unwrap_err();
        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::PayloadTooLarge],
            &[]
        ));
        let typed = err.downcast_ref::<DynamoError>().unwrap();
        assert_eq!(typed.message(), MAX_MESSAGE_SIZE_USER_MESSAGE);
        assert_eq!(typed.public_message(), Some(MAX_MESSAGE_SIZE_USER_MESSAGE));
        assert!(err.chain().any(|cause| cause.to_string().contains("1025")));
    }

    #[tokio::test]
    async fn only_terminal_read_errors_retire_the_connection() {
        use crate::codec::TcpResponseMessage;

        let (mut worker, reader) = tokio::io::duplex(1024);
        let queue = Arc::new(SegQueue::new());
        let healthy = Arc::new(AtomicBool::new(true));
        let writer_notify = Arc::new(tokio::sync::Notify::new());

        let (first_tx, first_rx) = oneshot::channel();
        let (cancelled_tx, cancelled_rx) = oneshot::channel();
        let (last_tx, last_rx) = oneshot::channel();
        queue.push(first_tx);
        queue.push(cancelled_tx);
        queue.push(last_tx);
        drop(cancelled_rx);

        let reader = tokio::spawn(TcpConnection::reader_task(
            Box::new(reader),
            queue,
            healthy.clone(),
            writer_notify.clone(),
            Arc::new(AtomicU64::new(0)),
        ));
        tokio::time::timeout(Duration::from_secs(1), async {
            let drained = Bytes::from(format!("{} test", crate::ACK_REQUEST_TOO_LARGE_PREFIX));
            let ack = TcpResponseMessage::new(drained.clone()).encode().unwrap();
            worker.write_all(&ack).await.unwrap();
            assert_eq!(first_rx.await.unwrap().unwrap(), drained);
            assert!(healthy.load(Ordering::Relaxed));

            // Even a canceled caller must retire the socket on a terminal read error.
            let rejection = TcpResponseMessage::new(Bytes::from_static(b"Read error: bad record"))
                .encode()
                .unwrap();
            worker.write_all(&rejection).await.unwrap();

            writer_notify.notified().await;
            assert!(!healthy.load(Ordering::Relaxed));
            drop(worker);
            assert!(last_rx.await.unwrap().is_err());
            reader.await.unwrap().unwrap();
        })
        .await
        .expect("the reader should retire the socket before the worker closes it");
    }

    #[tokio::test]
    async fn test_oversized_request_is_rejected_before_connect() {
        let mut client = TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(1),
            pool_size: 1,
            channel_buffer: 1,
        })
        .unwrap();
        client.max_message_size = 64;

        let err = client
            .send_request(
                "127.0.0.1:1/generate".to_string(),
                Bytes::from(vec![0; 64]),
                Headers::new(),
            )
            .await
            .unwrap_err();

        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::PayloadTooLarge],
            &[]
        ));
        assert!(!match_error_chain(
            err.as_ref(),
            &[ErrorType::CannotConnect],
            &[]
        ));
        assert!(client.pool.hosts.is_empty());
        assert_eq!(client.stats.requests_sent.load(Ordering::Relaxed), 0);
        assert_eq!(client.stats.bytes_sent.load(Ordering::Relaxed), 0);
        assert_eq!(client.stats.errors.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_unencodable_request_is_rejected_before_connect() {
        let client = TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(1),
            pool_size: 1,
            channel_buffer: 1,
        })
        .unwrap();
        let endpoint = "x".repeat(u16::MAX as usize + 1);

        let err = client
            .send_request(
                format!("127.0.0.1:1/{endpoint}"),
                Bytes::from_static(b"ping"),
                Headers::new(),
            )
            .await
            .unwrap_err();

        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::InvalidArgument],
            &[]
        ));
        assert!(!match_error_chain(
            err.as_ref(),
            &[ErrorType::CannotConnect],
            &[]
        ));
        let typed = err.downcast_ref::<DynamoError>().unwrap();
        assert_eq!(typed.message(), INVALID_REQUEST_USER_MESSAGE);
        assert!(
            err.chain()
                .any(|cause| cause.to_string().contains("Endpoint path too long"))
        );
        assert!(client.pool.hosts.is_empty());
        assert_eq!(client.stats.requests_sent.load(Ordering::Relaxed), 0);
        assert_eq!(client.stats.bytes_sent.load(Ordering::Relaxed), 0);
        assert_eq!(client.stats.errors.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_cold_connection_failure_is_cannot_connect() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let client = TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(1),
            pool_size: 1,
            channel_buffer: 1,
        })
        .unwrap();

        let err = client
            .send_request(
                format!("{addr}/generate"),
                Bytes::from_static(b"ping"),
                Headers::new(),
            )
            .await
            .unwrap_err();

        assert!(dynamo_error::match_error_chain(
            err.as_ref(),
            &[dynamo_error::ErrorType::CannotConnect],
            &[],
        ));
        assert!(
            err.chain().count() > 1,
            "cold connection failure must retain its cause"
        );
        assert_eq!(client.stats.errors.load(Ordering::Relaxed), 1);
        assert!(
            client.pool.hosts.get(&addr).unwrap().failed_dial_since(0),
            "a failed dial must be remembered for connect-gate waiters"
        );
    }

    /// A CAS loser that exhausts its connect retries after another task's dial
    /// to the address failed must report `CannotConnect`, so the router can
    /// quarantine the worker and migrate the request.
    #[tokio::test(start_paused = true)]
    async fn test_connect_retry_exhaustion_after_failed_dial_is_cannot_connect() {
        let pool = HostPool::new(
            "127.0.0.1:1".parse().unwrap(),
            &TcpRequestConfig {
                connect_timeout: Duration::from_millis(50),
                ..Default::default()
            },
        );
        // Another task holds the connect gate, and its dial fails while this
        // task waits.
        pool.connecting.store(true, Ordering::Release);
        let limiter = tokio::sync::Semaphore::new(1);
        let (result, ()) = tokio::join!(pool.get_connection(&limiter), async {
            tokio::time::sleep(Duration::from_millis(125)).await;
            pool.record_dial(true);
        });
        let err = match result {
            Ok(_) => panic!("expected connect retry exhaustion"),
            Err(err) => err,
        };

        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::CannotConnect],
            &[],
        ));
        assert!(
            format!("{err:#}").contains("after 5 connect retries"),
            "unexpected error: {err:#}"
        );
    }

    /// Without a failed dial, retry exhaustion is local contention: it must be
    /// `Unavailable` (HTTP 503), not `CannotConnect`, so a healthy worker is not
    /// quarantined.
    #[tokio::test]
    async fn test_connect_retry_exhaustion_without_failed_dial_is_unavailable_not_cannot_connect() {
        let pool = HostPool::new(
            "127.0.0.1:1".parse().unwrap(),
            &TcpRequestConfig {
                connect_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        pool.connecting.store(true, Ordering::Release);

        let err = match pool.get_connection(&tokio::sync::Semaphore::new(1)).await {
            Ok(_) => panic!("expected connect retry exhaustion"),
            Err(err) => err,
        };

        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::Unavailable],
            &[],
        ));
        assert!(!match_error_chain(
            err.as_ref(),
            &[ErrorType::CannotConnect],
            &[],
        ));
        assert!(
            err.to_string().contains("after 5 connect retries"),
            "unexpected error: {err:#}"
        );
    }

    /// A dial that failed before the waiter started does not count: the worker
    /// may have recovered while the gate owner waits for a global connect
    /// permit, so retry exhaustion must be `Unavailable`, not `CannotConnect`.
    #[tokio::test]
    async fn test_connect_retry_exhaustion_after_prior_failed_dial_is_unavailable() {
        let pool = HostPool::new(
            "127.0.0.1:1".parse().unwrap(),
            &TcpRequestConfig {
                connect_timeout: Duration::from_millis(20),
                ..Default::default()
            },
        );
        pool.record_dial(true);
        let limiter = tokio::sync::Semaphore::new(1);
        let permit = limiter.acquire().await.unwrap();

        // The first task wins the connect gate and blocks on the held permit;
        // the second waits on the gate until its retries run out.
        let (_owner, waiter) = tokio::join!(pool.get_connection(&limiter), async {
            let result = pool.get_connection(&limiter).await;
            drop(permit);
            result
        });
        let err = match waiter {
            Ok(_) => panic!("expected connect retry exhaustion"),
            Err(err) => err,
        };

        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::Unavailable],
            &[],
        ));
        assert!(!match_error_chain(
            err.as_ref(),
            &[ErrorType::CannotConnect],
            &[],
        ));
    }

    #[tokio::test]
    async fn test_closed_connect_limiter_is_not_cannot_connect() {
        let client = TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(1),
            pool_size: 1,
            channel_buffer: 1,
        })
        .unwrap();
        client.pool.connect_limiter.close();

        let err = client
            .send_request(
                "127.0.0.1:1/generate".to_string(),
                Bytes::from_static(b"ping"),
                Headers::new(),
            )
            .await
            .unwrap_err();

        assert!(!dynamo_error::match_error_chain(
            err.as_ref(),
            &[dynamo_error::ErrorType::CannotConnect],
            &[],
        ));
        assert!(err.to_string().contains("Global connect limiter closed"));
        assert_eq!(client.stats.errors.load(Ordering::Relaxed), 1);
    }

    async fn echo_requests(stream: TcpStream) {
        let (mut read_half, mut write_half) = tokio::io::split(stream);
        loop {
            let mut len_buf = [0u8; 2];
            if read_half.read_exact(&mut len_buf).await.is_err() {
                break;
            }
            let path_len = u16::from_be_bytes(len_buf) as usize;
            let mut path_buf = vec![0u8; path_len];
            if read_half.read_exact(&mut path_buf).await.is_err() {
                break;
            }

            let mut headers_len_buf = [0u8; 2];
            if read_half.read_exact(&mut headers_len_buf).await.is_err() {
                break;
            }
            let headers_len = u16::from_be_bytes(headers_len_buf) as usize;
            let mut headers_buf = vec![0u8; headers_len];
            if read_half.read_exact(&mut headers_buf).await.is_err() {
                break;
            }

            let mut payload_len_buf = [0u8; 4];
            if read_half.read_exact(&mut payload_len_buf).await.is_err() {
                break;
            }
            let payload_len = u32::from_be_bytes(payload_len_buf) as usize;
            let mut payload = vec![0u8; payload_len];
            if read_half.read_exact(&mut payload).await.is_err() {
                break;
            }

            use crate::codec::TcpResponseMessage;
            let encoded = TcpResponseMessage::new(Bytes::from(payload))
                .encode()
                .unwrap();
            if write_half.write_all(&encoded).await.is_err() {
                break;
            }
        }
    }

    /// Helper: spawn a mock TCP server that echoes requests.
    /// Returns (listener_addr, connection_count_tracker).
    async fn spawn_echo_server() -> (SocketAddr, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let conn_count = Arc::new(AtomicUsize::new(0));
        let conn_count_clone = conn_count.clone();

        tokio::spawn(async move {
            loop {
                let result = listener.accept().await;
                if result.is_err() {
                    break;
                }
                let (stream, _) = result.unwrap();
                conn_count_clone.fetch_add(1, Ordering::SeqCst);

                tokio::spawn(echo_requests(stream));
            }
        });

        (addr, conn_count)
    }

    #[tokio::test]
    async fn test_local_tls_setup_failure_does_not_mark_worker_unreachable() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::test_local_tls_setup_failure_does_not_mark_worker_unreachable"
            ),
            &[],
        ) {
            return;
        }

        let (cert, key) = self_signed_pair();
        let server_config =
            dynamo_transports::tls_utils::server_tls_config(cert.path(), key.path(), None).unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server_config));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let pool = HostPool::new(
            addr,
            &TcpRequestConfig {
                connect_timeout: Duration::from_millis(50),
                ..Default::default()
            },
        );
        let missing_ca = tempfile::tempdir().unwrap().path().join("missing-ca.pem");
        let limiter = tokio::sync::Semaphore::new(1);
        let permit = limiter.acquire().await.unwrap();

        let (owner, waiter, ()) = temp_env::async_with_vars(
            [
                (
                    "DYN_TCP_TLS_CA_CERT_PATH",
                    Some(missing_ca.to_str().unwrap()),
                ),
                ("DYN_TCP_TLS_INSECURE", None),
                ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
                ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
            ],
            async {
                tokio::join!(
                    async {
                        let result = pool.get_connection(&limiter).await;
                        // Hold the gate again before the notified waiter runs,
                        // so it exhausts retries after the local setup failure.
                        pool.connecting.store(true, Ordering::Release);
                        result
                    },
                    pool.get_connection(&limiter),
                    async {
                        tokio::time::sleep(Duration::from_millis(125)).await;
                        drop(permit);
                    },
                )
            },
        )
        .await;
        let owner_error = owner.err().expect("missing CA must fail TLS setup");
        assert!(!match_error_chain(
            owner_error.as_ref(),
            &[ErrorType::CannotConnect],
            &[]
        ));
        assert_eq!(pool.dial_outcome.load(Ordering::Acquire), 0);
        let waiter_error = waiter.err().expect("waiter must exhaust retries");
        assert!(match_error_chain(
            waiter_error.as_ref(),
            &[ErrorType::Unavailable],
            &[]
        ));
        assert!(!match_error_chain(
            waiter_error.as_ref(),
            &[ErrorType::CannotConnect],
            &[]
        ));

        pool.connecting.store(false, Ordering::Release);
        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.unwrap();
            acceptor.accept(tcp).await.unwrap()
        });
        let connection = temp_env::async_with_vars(
            [
                (
                    "DYN_TCP_TLS_CA_CERT_PATH",
                    Some(cert.path().to_str().unwrap()),
                ),
                ("DYN_TCP_TLS_SERVER_NAME", Some("localhost")),
                ("DYN_TCP_TLS_INSECURE", None),
                ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
                ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
            ],
            tokio::time::timeout(Duration::from_secs(5), pool.get_connection(&limiter)),
        )
        .await
        .unwrap()
        .unwrap();
        let _server_stream = tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap();
        assert!(connection.is_healthy());
        assert!(!pool.failed_dial_since(0));
    }

    /// Env parsing for the request-plane client connector (independent of the
    /// process-global `OnceCell`): no TLS env → no connector; CA or insecure →
    /// connector built.
    #[test]
    fn request_plane_tls_connector_from_env_parses() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::request_plane_tls_connector_from_env_parses"
            ),
            &[],
        ) {
            return;
        }

        let (cert, key) = self_signed_pair();
        // Clear every var the builder reads (incl. the client-identity vars) so
        // ambient mTLS settings can't flip the "no TLS -> plaintext" assertion.
        temp_env::with_vars_unset(
            [
                "DYN_TCP_TLS_CA_CERT_PATH",
                "DYN_TCP_TLS_INSECURE",
                "DYN_TCP_TLS_CLIENT_CERT_PATH",
                "DYN_TCP_TLS_CLIENT_KEY_PATH",
            ],
            || {
                assert!(
                    build_request_plane_tls_connector_from_env()
                        .unwrap()
                        .is_none()
                );
            },
        );
        // CA only -> TLS.
        temp_env::with_vars(
            [
                (
                    "DYN_TCP_TLS_CA_CERT_PATH",
                    Some(cert.path().to_str().unwrap()),
                ),
                ("DYN_TCP_TLS_INSECURE", None),
                ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
                ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
            ],
            || {
                assert!(
                    build_request_plane_tls_connector_from_env()
                        .unwrap()
                        .is_some()
                );
            },
        );
        // Insecure only -> TLS.
        temp_env::with_vars(
            [
                ("DYN_TCP_TLS_CA_CERT_PATH", None),
                ("DYN_TCP_TLS_INSECURE", Some("1")),
                ("DYN_TCP_TLS_CLIENT_CERT_PATH", None),
                ("DYN_TCP_TLS_CLIENT_KEY_PATH", None),
            ],
            || {
                assert!(
                    build_request_plane_tls_connector_from_env()
                        .unwrap()
                        .is_some()
                );
            },
        );
        // CA + client identity -> mTLS connector.
        temp_env::with_vars(
            [
                (
                    "DYN_TCP_TLS_CA_CERT_PATH",
                    Some(cert.path().to_str().unwrap()),
                ),
                ("DYN_TCP_TLS_INSECURE", None),
                (
                    "DYN_TCP_TLS_CLIENT_CERT_PATH",
                    Some(cert.path().to_str().unwrap()),
                ),
                (
                    "DYN_TCP_TLS_CLIENT_KEY_PATH",
                    Some(key.path().to_str().unwrap()),
                ),
            ],
            || {
                assert!(
                    build_request_plane_tls_connector_from_env()
                        .unwrap()
                        .is_some()
                );
            },
        );
    }

    #[test]
    fn request_plane_tls_connector_rejects_client_identity_without_ca() {
        let (cert, key) = self_signed_pair();
        // A client identity without a server CA (and not insecure) must fail closed.
        let error =
            build_request_plane_tls_connector(None, false, Some(cert.path()), Some(key.path()))
                .err()
                .expect("a client identity without a server CA must fail");
        assert!(
            error
                .to_string()
                .contains("DYN_TCP_TLS_CA_CERT_PATH is not set")
        );
    }

    // Accept one TLS connection, read a single request-plane frame, and echo its
    // payload back as a response frame. Shared by the TLS and mTLS e2e tests.
    async fn tls_echo_one_request(listener: TcpListener, acceptor: tokio_rustls::TlsAcceptor) {
        use crate::codec::TcpResponseMessage;
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let (tcp, _) = listener.accept().await.unwrap();
        let tls = acceptor.accept(tcp).await.expect("server TLS handshake");
        let (mut r, mut w) = tokio::io::split(tls);
        let mut path_len = [0u8; 2];
        r.read_exact(&mut path_len).await.unwrap();
        let mut path = vec![0u8; u16::from_be_bytes(path_len) as usize];
        r.read_exact(&mut path).await.unwrap();
        let mut headers_len = [0u8; 2];
        r.read_exact(&mut headers_len).await.unwrap();
        let mut headers = vec![0u8; u16::from_be_bytes(headers_len) as usize];
        r.read_exact(&mut headers).await.unwrap();
        let mut payload_len = [0u8; 4];
        r.read_exact(&mut payload_len).await.unwrap();
        let mut payload = vec![0u8; u32::from_be_bytes(payload_len) as usize];
        r.read_exact(&mut payload).await.unwrap();
        let resp = TcpResponseMessage::new(Bytes::from(payload));
        w.write_all(&resp.encode().unwrap()).await.unwrap();
        w.flush().await.unwrap();
    }

    /// End-to-end encrypted request through the **real** request-plane client
    /// path: `TcpConnection::connect_with_connector` performs the TLS handshake
    /// (SNI from `DYN_TCP_TLS_SERVER_NAME`), spawns the reader/writer tasks over
    /// boxed TLS I/O, and `send_request` frames a request that a TLS-wrapped echo
    /// server reads and replies to. Exercises handshake + SNI + boxed I/O +
    /// reader/writer + framing, not just a `tls_utils` round-trip.
    #[tokio::test]
    async fn request_plane_tls_end_to_end() {
        if crate::test_utils::run_isolated(
            concat!(module_path!(), "::request_plane_tls_end_to_end"),
            &[],
        ) {
            return;
        }

        // Self-signed cert (SAN=localhost), trusted as the CA by the client.
        let (cert, key) = self_signed_pair();
        let server_config =
            dynamo_transports::tls_utils::server_tls_config(cert.path(), key.path(), None).unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
        let client_config =
            dynamo_transports::tls_utils::client_tls_config(Some(cert.path()), false, None, None)
                .unwrap();
        let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));

        // TLS-wrapped echo server speaking the request-plane wire framing.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(tls_echo_one_request(listener, acceptor));

        // Drive the real client path with an explicit connector (no OnceCell) and
        // SNI supplied via env so it matches the cert's `localhost` SAN.
        let payload = Bytes::from_static(b"encrypted-request-plane-payload");
        let expected = payload.clone();
        let response = temp_env::async_with_vars(
            [("DYN_TCP_TLS_SERVER_NAME", Some("localhost"))],
            async move {
                let conn = TcpConnection::connect_with_connector(
                    addr,
                    Duration::from_secs(5),
                    10,
                    Some(&connector),
                )
                .await
                .expect("client connect + TLS handshake");
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(payload, &headers)
                    .await
                    .expect("send_request over TLS")
            },
        )
        .await;

        assert_eq!(
            response, expected,
            "payload should round-trip through the encrypted request plane"
        );
    }

    /// Same production path as `request_plane_tls_end_to_end`, but mutually
    /// authenticated: the server requires a client certificate (built with a
    /// client CA) and the real client path presents a CA-signed identity. Proves
    /// `TcpConnection::connect_with_connector` + `send_request` work end-to-end
    /// when the server enforces mTLS.
    #[tokio::test]
    async fn request_plane_mtls_end_to_end() {
        if crate::test_utils::run_isolated(
            concat!(module_path!(), "::request_plane_mtls_end_to_end"),
            &[],
        ) {
            return;
        }

        let (ca, server_cert, server_key, client_cert, client_key) = mtls_chain();
        let server_config = dynamo_transports::tls_utils::server_tls_config(
            server_cert.path(),
            server_key.path(),
            Some(ca.path()),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
        let client_config = dynamo_transports::tls_utils::client_tls_config(
            Some(ca.path()),
            false,
            Some(client_cert.path()),
            Some(client_key.path()),
        )
        .unwrap();
        let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(client_config));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(tls_echo_one_request(listener, acceptor));

        let payload = Bytes::from_static(b"encrypted-mtls-request-plane-payload");
        let expected = payload.clone();
        let response = temp_env::async_with_vars(
            [("DYN_TCP_TLS_SERVER_NAME", Some("localhost"))],
            async move {
                let conn = TcpConnection::connect_with_connector(
                    addr,
                    Duration::from_secs(5),
                    10,
                    Some(&connector),
                )
                .await
                .expect("client connect + mTLS handshake");
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(payload, &headers)
                    .await
                    .expect("send_request over mTLS")
            },
        )
        .await;

        assert_eq!(
            response, expected,
            "payload should round-trip through the mutually-authenticated request plane"
        );
    }

    async fn spawn_active_echo_server() -> (SocketAddr, Arc<AtomicUsize>) {
        struct ActiveConnection(Arc<AtomicUsize>);

        impl Drop for ActiveConnection {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let active_connections = Arc::new(AtomicUsize::new(0));
        let tracker = active_connections.clone();

        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tracker.fetch_add(1, Ordering::SeqCst);
                let active = ActiveConnection(tracker.clone());
                tokio::spawn(async move {
                    let _active = active;
                    echo_requests(stream).await;
                });
            }
        });

        (addr, active_connections)
    }

    #[tokio::test]
    async fn dropping_client_closes_pooled_connections() {
        let (addr, active_connections) = spawn_active_echo_server().await;
        let client = TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
            pool_size: 1,
            channel_buffer: 1,
        })
        .unwrap();
        let mut headers = Headers::new();
        headers.insert("x-endpoint-path".to_string(), "test".to_string());

        client
            .send_request(addr.to_string(), Bytes::from_static(b"test"), headers)
            .await
            .unwrap();
        assert_eq!(active_connections.load(Ordering::SeqCst), 1);

        drop(client);

        tokio::time::timeout(Duration::from_secs(1), async {
            while active_connections.load(Ordering::SeqCst) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dropping the TCP client left its pooled connection open");
    }

    struct RecordingWriter {
        written: Vec<u8>,
        max_per_write: Option<usize>,
        error_after_calls: Option<usize>,
        write_zero: bool,
        calls: usize,
    }

    impl RecordingWriter {
        fn new(max_per_write: Option<usize>) -> Self {
            Self {
                written: Vec::new(),
                max_per_write,
                error_after_calls: None,
                write_zero: false,
                calls: 0,
            }
        }

        fn write_zero() -> Self {
            Self {
                write_zero: true,
                ..Self::new(None)
            }
        }

        fn error_after_calls(max_per_write: usize, error_after_calls: usize) -> Self {
            Self {
                max_per_write: Some(max_per_write),
                error_after_calls: Some(error_after_calls),
                ..Self::new(None)
            }
        }

        fn write_slices(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
            if self.write_zero {
                return Ok(0);
            }
            if self
                .error_after_calls
                .is_some_and(|limit| self.calls >= limit)
            {
                return Err(io::Error::other("injected write error"));
            }
            self.calls += 1;

            let available: usize = bufs.iter().map(|buf| buf.len()).sum();
            let to_write = self.max_per_write.unwrap_or(available).min(available);
            let mut remaining = to_write;
            for buf in bufs {
                if remaining == 0 {
                    break;
                }
                let n = remaining.min(buf.len());
                self.written.extend_from_slice(&buf[..n]);
                remaining -= n;
            }
            Ok(to_write)
        }
    }

    impl AsyncWrite for RecordingWriter {
        fn poll_write(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<io::Result<usize>> {
            self.poll_write_vectored(_cx, &[IoSlice::new(buf)])
        }

        fn poll_write_vectored(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            bufs: &[IoSlice<'_>],
        ) -> Poll<io::Result<usize>> {
            Poll::Ready(self.get_mut().write_slices(bufs))
        }

        fn is_write_vectored(&self) -> bool {
            true
        }

        fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn test_tcp_write_buffer_coalesces_small_chunks_and_preserves_large_payload() {
        let payload = Bytes::from(vec![b'p'; WRITE_FLATTEN_THRESHOLD]);
        let payload_ptr = payload.as_ptr();
        let mut write_buf = TcpWriteBuffer::new();

        write_buf.write(Bytes::from_static(b"header"));
        write_buf.write(payload.clone());
        write_buf.write(Bytes::from_static(b"tail"));

        assert_eq!(write_buf.write_buf.len(), 2);
        assert_eq!(write_buf.write_buf.get(1).unwrap().as_ptr(), payload_ptr);
        assert_eq!(write_buf.flattened_writes.as_ref(), b"tail");

        let expected = [b"header".as_slice(), payload.as_ref(), b"tail".as_slice()].concat();
        let queued_len = write_buf.queued_len();
        let mut writer = RecordingWriter::new(None);
        let written = write_buf.write_all(&mut writer).await.unwrap();

        assert_eq!(written, queued_len);
        assert_eq!(writer.written, expected);
        assert!(write_buf.is_empty());
    }

    #[tokio::test]
    async fn test_tcp_write_buffer_handles_partial_writes_across_chunk_boundaries() {
        let payload = Bytes::from(vec![b'x'; WRITE_FLATTEN_THRESHOLD + 11]);
        let mut write_buf = TcpWriteBuffer::new();
        write_buf.write(Bytes::from_static(b"abc"));
        write_buf.write(payload.clone());
        write_buf.write(Bytes::from_static(b"xyz"));

        let expected = [b"abc".as_slice(), payload.as_ref(), b"xyz".as_slice()].concat();
        let mut writer = RecordingWriter::new(Some(7));
        let written = write_buf.write_all(&mut writer).await.unwrap();

        assert_eq!(written, expected.len());
        assert_eq!(writer.written, expected);
        assert!(writer.calls > 1);
        assert!(write_buf.is_empty());
    }

    #[tokio::test]
    async fn test_tcp_write_buffer_write_zero_errors() {
        let mut write_buf = TcpWriteBuffer::new();
        write_buf.write(Bytes::from_static(b"abc"));

        let err = write_buf
            .write_all(&mut RecordingWriter::write_zero())
            .await
            .unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::WriteZero);
    }

    #[tokio::test]
    async fn test_tcp_write_buffer_mid_batch_error_surfaces() {
        let payload = Bytes::from(vec![b'x'; WRITE_FLATTEN_THRESHOLD + 11]);
        let mut write_buf = TcpWriteBuffer::new();
        write_buf.write(Bytes::from_static(b"abc"));
        write_buf.write(payload);

        let mut writer = RecordingWriter::error_after_calls(5, 1);
        let err = write_buf.write_all(&mut writer).await.unwrap_err();

        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(writer.written.len(), 5);
    }

    async fn write_ack(stream: &mut TcpStream) {
        let ack = crate::codec::TcpResponseMessage::empty().encode().unwrap();
        stream.write_all(&ack).await.unwrap();
    }

    fn client_with_timeout(request_timeout: Duration) -> TcpRequestClient {
        TcpRequestClient::with_config(TcpRequestConfig {
            request_timeout,
            ..Default::default()
        })
        .unwrap()
    }

    fn endpoint_headers() -> Headers {
        Headers::from([("x-endpoint-path".to_string(), "test".to_string())])
    }

    #[tokio::test]
    async fn silent_connection_is_replaced_but_its_inflight_request_finishes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = client_with_timeout(Duration::from_millis(500));

        // This request has no deadline of its own, like one sent just before the timeout below.
        let silent = client.pool.get_connection(addr).await.unwrap();
        let (mut silent_peer, _) = listener.accept().await.unwrap();
        let weak = Arc::downgrade(&silent);
        let inflight = tokio::spawn(async move {
            silent
                .send_request(Bytes::from("x"), &endpoint_headers())
                .await
        });
        ZeroCopyTcpDecoder::new()
            .read_message(&mut silent_peer)
            .await
            .unwrap();

        let err = client
            .send_request(format!("{addr}/test"), Bytes::from("x"), Headers::new())
            .await
            .unwrap_err();
        assert!(match_error_chain(
            err.as_ref(),
            &[ErrorType::ConnectionTimeout],
            &[]
        ));
        assert_eq!(
            weak.strong_count(),
            1,
            "only the in-flight request should still hold the retired connection"
        );

        // Only the silent connection should run into the deadline, even on a slow machine.
        client.config.request_timeout = Duration::from_secs(5);
        let send = client.send_request(format!("{addr}/test"), Bytes::from("x"), Headers::new());
        let (next, _) = tokio::join!(send, async {
            let (mut peer, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
                .await
                .expect("the next request should dial a new connection")
                .unwrap();
            ZeroCopyTcpDecoder::new()
                .read_message(&mut peer)
                .await
                .unwrap();
            write_ack(&mut peer).await;
        });
        next.unwrap();

        write_ack(&mut silent_peer).await;
        tokio::time::timeout(Duration::from_secs(5), inflight)
            .await
            .expect("the in-flight request should get its late response")
            .unwrap()
            .unwrap();
        assert!(
            weak.upgrade().is_none(),
            "the retired connection should close after its last request"
        );
    }

    #[tokio::test]
    async fn checkout_dials_when_its_connection_retires_meanwhile() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let conn = Arc::new(
            TcpConnection::connect(addr, Duration::from_secs(5), 1)
                .await
                .unwrap(),
        );
        // Nothing listens on this address, so each dial fails at once.
        let refused = {
            let closed = TcpListener::bind("127.0.0.1:0").await.unwrap();
            closed.local_addr().unwrap()
        };
        let config = TcpRequestConfig {
            pool_size: 2,
            ..Default::default()
        };
        let limiter = tokio::sync::Semaphore::new(1);
        let spin = |times| (0..times).for_each(|_| std::hint::spin_loop());

        // The timed-out request frees its slot shortly before it retires the connection.
        // The checkout has to look in between, so the rounds shift the two against each other.
        for round in 0..2000 {
            let pool = Arc::new(HostPool::new(refused, &config));
            {
                let mut lru = pool.lru.lock();
                lru.put(0, conn.clone());
                pool.publish_snapshot(&lru);
            }
            conn.retired.store(false, Ordering::Relaxed);
            conn.inflight.fetch_add(1, Ordering::Release);
            let slot = InflightGuard(conn.inflight.clone());
            let ready = Arc::new(AtomicBool::new(false));
            let go = Arc::new(AtomicBool::new(false));
            let timed_out = std::thread::spawn({
                let (pool, conn) = (pool.clone(), conn.clone());
                let (ready, go) = (ready.clone(), go.clone());
                move || {
                    ready.store(true, Ordering::Release);
                    while !go.load(Ordering::Acquire) {
                        std::hint::spin_loop();
                    }
                    spin(round % 97);
                    drop(slot);
                    spin(round % 61);
                    pool.retire(&conn);
                }
            });
            while !ready.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            go.store(true, Ordering::Release);
            if let Err(err) = pool.get_connection(&limiter).await {
                assert!(
                    match_error_chain(err.as_ref(), &[ErrorType::CannotConnect], &[]),
                    "expected a dial, got: {err}"
                );
            }
            timed_out.join().unwrap();
        }
    }

    #[tokio::test]
    async fn connection_that_answers_other_requests_survives_a_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = client_with_timeout(Duration::from_secs(60));

        let conn = client.pool.get_connection(addr).await.unwrap();
        let (mut peer, _) = listener.accept().await.unwrap();
        let mut decoder = ZeroCopyTcpDecoder::new();
        let earlier = {
            let conn = conn.clone();
            tokio::spawn(async move {
                conn.send_request(Bytes::from("x"), &endpoint_headers())
                    .await
            })
        };
        decoder.read_message(&mut peer).await.unwrap();

        let (later, _) = tokio::join!(
            client.send_request(format!("{addr}/test"), Bytes::from("x"), Headers::new()),
            async {
                decoder.read_message(&mut peer).await.unwrap();
                write_ack(&mut peer).await;
                earlier.await.unwrap().unwrap();
                // Nothing else can happen now, so the paused clock jumps to the deadline.
                tokio::time::pause();
            }
        );
        assert!(match_error_chain(
            later.unwrap_err().as_ref(),
            &[ErrorType::ConnectionTimeout],
            &[]
        ));
        let same = client.pool.get_connection(addr).await.unwrap();
        assert!(Arc::ptr_eq(&conn, &same));
    }

    #[tokio::test]
    async fn test_concurrent_requests_single_connection() {
        use crate::codec::TcpResponseMessage;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let request_count = Arc::new(AtomicUsize::new(0));
        let request_count_clone = request_count.clone();

        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut read_half, mut write_half) = tokio::io::split(stream);

            for _ in 0..5 {
                let mut len_buf = [0u8; 2];
                if read_half.read_exact(&mut len_buf).await.is_err() {
                    break;
                }
                let path_len = u16::from_be_bytes(len_buf) as usize;
                let mut path_buf = vec![0u8; path_len];
                if read_half.read_exact(&mut path_buf).await.is_err() {
                    break;
                }

                let mut headers_len_buf = [0u8; 2];
                if read_half.read_exact(&mut headers_len_buf).await.is_err() {
                    break;
                }
                let headers_len = u16::from_be_bytes(headers_len_buf) as usize;
                let mut headers_buf = vec![0u8; headers_len];
                if read_half.read_exact(&mut headers_buf).await.is_err() {
                    break;
                }

                let mut len_buf = [0u8; 4];
                if read_half.read_exact(&mut len_buf).await.is_err() {
                    break;
                }
                let payload_len = u32::from_be_bytes(len_buf) as usize;
                let mut payload_buf = vec![0u8; payload_len];
                if read_half.read_exact(&mut payload_buf).await.is_err() {
                    break;
                }

                request_count_clone.fetch_add(1, Ordering::SeqCst);

                let response = TcpResponseMessage::new(Bytes::from(payload_buf));
                let encoded = response.encode().unwrap();
                if write_half.write_all(&encoded).await.is_err() {
                    break;
                }
            }
        });

        let conn = Arc::new(
            TcpConnection::connect(addr, Duration::from_secs(5), 10)
                .await
                .unwrap(),
        );
        assert!(conn.is_healthy(), "New connection should be healthy");

        let mut handles = vec![];
        for i in 0..5 {
            let conn = conn.clone();
            let handle = tokio::spawn(async move {
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                let payload = format!("request_{}", i);
                conn.send_request(Bytes::from(payload.clone()), &headers)
                    .await
                    .map(|response| (payload, response))
            });
            handles.push(handle);
        }

        let mut results = vec![];
        for handle in handles {
            let result = handle.await.unwrap();
            assert!(result.is_ok(), "Request should succeed");
            results.push(result.unwrap());
        }

        assert_eq!(results.len(), 5);
        assert_eq!(
            request_count.load(Ordering::SeqCst),
            5,
            "Server should have received 5 requests"
        );
    }

    #[tokio::test]
    async fn test_lru_connection_reuse() {
        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
            pool_size: 4,
            channel_buffer: 10,
        };
        let pool = TcpConnectionPool::new(config);

        // Get connection twice sequentially -- should reuse the same TCP connection
        let conn1 = pool.get_connection(addr).await.unwrap();
        let mut headers = Headers::new();
        headers.insert("x-endpoint-path".to_string(), "test".to_string());
        let _ = conn1
            .send_request(Bytes::from("ping1"), &headers)
            .await
            .unwrap();
        drop(conn1); // Arc ref dropped, but conn stays in pool

        let conn2 = pool.get_connection(addr).await.unwrap();
        let _ = conn2
            .send_request(Bytes::from("ping2"), &headers)
            .await
            .unwrap();
        drop(conn2);

        assert_eq!(
            conn_count.load(Ordering::SeqCst),
            1,
            "Should reuse connection from pool (1 TCP connection total)"
        );
    }

    #[tokio::test]
    async fn test_lru_eviction_keeps_inflight_alive() {
        let (addr, _conn_count) = spawn_echo_server().await;

        // Pool size 1 so we can evict easily
        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
            pool_size: 1,
            channel_buffer: 10,
        };
        let pool = TcpConnectionPool::new(config);

        // Get a connection and hold the Arc
        let conn = pool.get_connection(addr).await.unwrap();

        // Mark it unhealthy to force the pool to create a new one
        conn.healthy.store(false, Ordering::Relaxed);

        // Getting another connection should create a new one (old one evicted from LRU)
        let conn2 = pool.get_connection(addr).await.unwrap();
        assert!(conn2.is_healthy());

        // Original conn Arc is still alive (not dropped) -- it just can't be used
        assert!(!conn.is_healthy());
        // The Arc keeps the resources alive even though LRU evicted it
        assert!(Arc::strong_count(&conn.writer_handle) >= 1);
    }

    #[tokio::test]
    async fn test_high_concurrency_bounded_connections() {
        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 2,
            channel_buffer: 50,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        let mut handles = vec![];
        for i in 0..500 {
            let pool = pool.clone();
            handles.push(tokio::spawn(async move {
                let conn = pool.get_connection(addr).await?;
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(Bytes::from(format!("req_{}", i)), &headers)
                    .await
            }));
        }

        let mut ok_count = 0;
        for handle in handles {
            if handle.await.unwrap().is_ok() {
                ok_count += 1;
            }
        }

        let total_conns = conn_count.load(Ordering::SeqCst);
        assert!(
            total_conns <= 2,
            "Should create at most pool_size (2) connections, got {}",
            total_conns
        );
        assert!(ok_count > 0, "At least some requests should succeed");
    }

    #[tokio::test]
    async fn test_server_crash_recovery() {
        // Start a server we can kill
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let cancel = tokio_util::sync::CancellationToken::new();
        let cancel_clone = cancel.clone();

        let server_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    result = listener.accept() => {
                        if let Ok((stream, _)) = result {
                            let cancel = cancel_clone.clone();
                            tokio::spawn(async move {
                                let (mut read_half, mut write_half) = tokio::io::split(stream);
                                loop {
                                    tokio::select! {
                                        _ = cancel.cancelled() => break,
                                        result = async {
                                            let mut len_buf = [0u8; 2];
                                            read_half.read_exact(&mut len_buf).await?;
                                            let path_len = u16::from_be_bytes(len_buf) as usize;
                                            let mut buf = vec![0u8; path_len];
                                            read_half.read_exact(&mut buf).await?;
                                            let mut hlen = [0u8; 2];
                                            read_half.read_exact(&mut hlen).await?;
                                            let hl = u16::from_be_bytes(hlen) as usize;
                                            let mut hbuf = vec![0u8; hl];
                                            read_half.read_exact(&mut hbuf).await?;
                                            let mut plen = [0u8; 4];
                                            read_half.read_exact(&mut plen).await?;
                                            let pl = u32::from_be_bytes(plen) as usize;
                                            let mut pbuf = vec![0u8; pl];
                                            read_half.read_exact(&mut pbuf).await?;

                                            use crate::codec::TcpResponseMessage;
                                            let resp = TcpResponseMessage::new(Bytes::from(pbuf));
                                            let enc = resp.encode()?;
                                            write_half.write_all(&enc).await?;
                                            Ok::<_, anyhow::Error>(())
                                        } => {
                                            if result.is_err() { break; }
                                        }
                                    }
                                }
                            });
                        }
                    }
                    _ = cancel_clone.cancelled() => break,
                }
            }
        });

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(2),
            connect_timeout: Duration::from_secs(2),
            pool_size: 2,
            channel_buffer: 10,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // Use pool successfully
        let conn = pool.get_connection(addr).await.unwrap();
        let mut headers = Headers::new();
        headers.insert("x-endpoint-path".to_string(), "test".to_string());
        let result = conn
            .send_request(Bytes::from("before_crash"), &headers)
            .await;
        assert!(result.is_ok());
        drop(conn);

        // Kill the server
        cancel.cancel();
        let _ = server_task.await;

        // Requests should fail (server is gone)
        tokio::time::sleep(Duration::from_millis(50)).await;
        let conn = pool.get_connection(addr).await;
        // Pool should either fail to connect or return an unhealthy conn
        if let Ok(conn) = conn {
            let result = conn
                .send_request(Bytes::from("after_crash"), &headers)
                .await;
            // Either send fails or connection is unhealthy
            assert!(result.is_err() || !conn.is_healthy());
        }

        // Start a new server on the same port
        let listener2 = TcpListener::bind(addr).await.unwrap();
        tokio::spawn(async move {
            loop {
                let result = listener2.accept().await;
                if result.is_err() {
                    break;
                }
                let (stream, _) = result.unwrap();
                tokio::spawn(async move {
                    let (mut read_half, mut write_half) = tokio::io::split(stream);
                    loop {
                        let mut len_buf = [0u8; 2];
                        if read_half.read_exact(&mut len_buf).await.is_err() {
                            break;
                        }
                        let path_len = u16::from_be_bytes(len_buf) as usize;
                        let mut buf = vec![0u8; path_len];
                        if read_half.read_exact(&mut buf).await.is_err() {
                            break;
                        }
                        let mut hlen = [0u8; 2];
                        if read_half.read_exact(&mut hlen).await.is_err() {
                            break;
                        }
                        let hl = u16::from_be_bytes(hlen) as usize;
                        let mut hbuf = vec![0u8; hl];
                        if read_half.read_exact(&mut hbuf).await.is_err() {
                            break;
                        }
                        let mut plen = [0u8; 4];
                        if read_half.read_exact(&mut plen).await.is_err() {
                            break;
                        }
                        let pl = u32::from_be_bytes(plen) as usize;
                        let mut pbuf = vec![0u8; pl];
                        if read_half.read_exact(&mut pbuf).await.is_err() {
                            break;
                        }

                        use crate::codec::TcpResponseMessage;
                        let resp = TcpResponseMessage::new(Bytes::from(pbuf));
                        let enc = resp.encode().unwrap();
                        if write_half.write_all(&enc).await.is_err() {
                            break;
                        }
                    }
                });
            }
        });

        // Pool should heal: get new connection and succeed
        tokio::time::sleep(Duration::from_millis(100)).await;
        let conn = pool.get_connection(addr).await.unwrap();
        let result = conn
            .send_request(Bytes::from("after_recovery"), &headers)
            .await;
        assert!(result.is_ok(), "Pool should heal after server recovery");
    }

    #[tokio::test]
    async fn test_pool_scales_under_pressure() {
        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 4,
            channel_buffer: 1, // Very small buffer to force saturation quickly
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // Send enough concurrent requests to saturate channel_buffer=1
        let mut handles = vec![];
        for i in 0..20 {
            let pool = pool.clone();
            handles.push(tokio::spawn(async move {
                let conn = pool.get_connection(addr).await?;
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(Bytes::from(format!("req_{}", i)), &headers)
                    .await
            }));
        }

        for handle in handles {
            let _ = handle.await.unwrap();
        }

        let total_conns = conn_count.load(Ordering::SeqCst);
        assert!(
            total_conns > 1,
            "Pool should scale beyond 1 connection under pressure, got {}",
            total_conns
        );
        assert!(
            total_conns <= 4,
            "Pool should not exceed pool_size (4), got {}",
            total_conns
        );
    }

    #[tokio::test]
    async fn test_backpressure_small_channel() {
        let (addr, _conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 1,
            channel_buffer: 1,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // 50 requests through pool_size=1 buffer=1 -- all should complete via backpressure
        let mut handles = vec![];
        for i in 0..50 {
            let pool = pool.clone();
            handles.push(tokio::spawn(async move {
                let conn = pool.get_connection(addr).await?;
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(Bytes::from(format!("req_{}", i)), &headers)
                    .await
            }));
        }

        let mut ok_count = 0;
        for handle in handles {
            if handle.await.unwrap().is_ok() {
                ok_count += 1;
            }
        }

        assert_eq!(
            ok_count, 50,
            "All 50 requests should complete under backpressure"
        );
    }

    #[tokio::test]
    async fn test_no_recursive_retry_under_connect_contention() {
        // This test verifies that connect contention uses bounded retries, not recursion.
        // We test this by having many tasks race on a cold pool with pool_size=1.
        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 1,
            channel_buffer: 50,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // Many tasks racing, only one should connect
        let mut handles = vec![];
        for _ in 0..50 {
            let pool = pool.clone();
            handles.push(tokio::spawn(async move { pool.get_connection(addr).await }));
        }

        let mut connected = None;
        for handle in handles {
            if let Ok(connection) = handle.await.unwrap() {
                connected = Some(connection);
            }
        }

        // connect() can finish before the server task polls accept(). Wait for
        // a reply on the existing connection before reading its accept count.
        let connection = connected.expect("at least one task should get a connection");
        let headers = Headers::from([("x-endpoint-path".into(), "test".into())]);
        tokio::time::timeout(
            Duration::from_secs(5),
            connection.send_request(Bytes::from_static(b"ping"), &headers),
        )
        .await
        .expect("timed out waiting for the TCP echo")
        .unwrap();
        assert_eq!(
            conn_count.load(Ordering::SeqCst),
            1,
            "Only 1 TCP connection should be created"
        );
    }

    #[tokio::test]
    async fn test_global_connect_limiter_multi_host() {
        // Spawn servers on 4 different ports to simulate multiple hosts
        let mut addrs = vec![];
        let total_conns = Arc::new(AtomicUsize::new(0));

        for _ in 0..4 {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            addrs.push(addr);
            let total_conns = total_conns.clone();

            tokio::spawn(async move {
                loop {
                    let result = listener.accept().await;
                    if result.is_err() {
                        break;
                    }
                    let (stream, _) = result.unwrap();
                    total_conns.fetch_add(1, Ordering::SeqCst);

                    tokio::spawn(async move {
                        let (mut read_half, mut write_half) = tokio::io::split(stream);
                        loop {
                            let mut len_buf = [0u8; 2];
                            if read_half.read_exact(&mut len_buf).await.is_err() {
                                break;
                            }
                            let path_len = u16::from_be_bytes(len_buf) as usize;
                            let mut buf = vec![0u8; path_len];
                            if read_half.read_exact(&mut buf).await.is_err() {
                                break;
                            }
                            let mut hlen = [0u8; 2];
                            if read_half.read_exact(&mut hlen).await.is_err() {
                                break;
                            }
                            let hl = u16::from_be_bytes(hlen) as usize;
                            let mut hbuf = vec![0u8; hl];
                            if read_half.read_exact(&mut hbuf).await.is_err() {
                                break;
                            }
                            let mut plen = [0u8; 4];
                            if read_half.read_exact(&mut plen).await.is_err() {
                                break;
                            }
                            let pl = u32::from_be_bytes(plen) as usize;
                            let mut pbuf = vec![0u8; pl];
                            if read_half.read_exact(&mut pbuf).await.is_err() {
                                break;
                            }

                            use crate::codec::TcpResponseMessage;
                            let resp = TcpResponseMessage::new(Bytes::from(pbuf));
                            let enc = resp.encode().unwrap();
                            if write_half.write_all(&enc).await.is_err() {
                                break;
                            }
                        }
                    });
                }
            });
        }

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 2,
            channel_buffer: 50,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // Hit all 4 hosts concurrently
        let mut handles = vec![];
        for addr in &addrs {
            let pool = pool.clone();
            let addr = *addr;
            for i in 0..10 {
                let pool = pool.clone();
                handles.push(tokio::spawn(async move {
                    let conn = pool.get_connection(addr).await?;
                    let mut headers = Headers::new();
                    headers.insert("x-endpoint-path".to_string(), "test".to_string());
                    conn.send_request(Bytes::from(format!("req_{}", i)), &headers)
                        .await
                }));
            }
        }

        let mut ok_count = 0;
        for handle in handles {
            if handle.await.unwrap().is_ok() {
                ok_count += 1;
            }
        }

        assert!(
            ok_count > 0,
            "Requests across multiple hosts should succeed"
        );
        // Total connections across all hosts should be bounded
        let tc = total_conns.load(Ordering::SeqCst);
        assert!(
            tc <= 8,
            "Total connections across 4 hosts should be <= 4*pool_size(2)=8, got {}",
            tc
        );
    }

    #[tokio::test]
    async fn test_idle_host_pool_cleanup() {
        let (addr, _conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
            pool_size: 2,
            channel_buffer: 10,
        };
        let pool = TcpConnectionPool::new(config);
        // Override TTL to 0 for testing
        let pool = TcpConnectionPool {
            host_idle_ttl_ms: 0,
            ..pool
        };

        // Create a connection to populate the host entry
        let conn = pool.get_connection(addr).await.unwrap();
        let mut headers = Headers::new();
        headers.insert("x-endpoint-path".to_string(), "test".to_string());
        let _ = conn.send_request(Bytes::from("test"), &headers).await;
        drop(conn);

        assert!(pool.hosts.contains_key(&addr), "Host entry should exist");

        // Wait a tiny bit so the timestamp is stale
        tokio::time::sleep(Duration::from_millis(10)).await;

        pool.cleanup_idle_hosts();

        assert!(
            !pool.hosts.contains_key(&addr),
            "Idle host entry should be cleaned up"
        );
    }

    #[tokio::test]
    async fn test_unhealthy_connection_filtered() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        // Server that immediately closes connections
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                drop(stream);
            }
        });

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(1),
            connect_timeout: Duration::from_secs(1),
            pool_size: 2,
            channel_buffer: 10,
        };

        let result =
            TcpConnection::connect(addr, config.connect_timeout, config.channel_buffer).await;

        if let Ok(conn) = result {
            let mut headers = Headers::new();
            headers.insert("x-endpoint-path".to_string(), "test".to_string());
            let result = tokio::time::timeout(
                Duration::from_millis(250),
                conn.send_request(Bytes::from("test"), &headers),
            )
            .await;
            assert!(
                result.is_ok(),
                "send_request should fail promptly when the peer closes cleanly"
            );
            assert!(
                result.unwrap().is_err(),
                "clean peer close should surface as a request error"
            );

            // Connection should become unhealthy after server drops it
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(
                !conn.is_healthy(),
                "Connection should become unhealthy after peer closes it"
            );
        }
    }

    #[tokio::test]
    async fn test_warmup_pre_connects_on_instance_discovery() {
        use crate::request::{Instance, TransportType};

        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(5),
            pool_size: 4,
            channel_buffer: 10,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));
        let cancel_token = tokio_util::sync::CancellationToken::new();

        // Create a watch channel with no instances initially
        let (instance_tx, instance_rx) = tokio::sync::watch::channel::<Vec<Instance>>(Vec::new());

        // Start the warmup watcher
        pool.start_warmup_watcher(instance_rx, cancel_token.clone());

        // Let the watcher task start and begin polling changed()
        tokio::time::sleep(Duration::from_millis(50)).await;

        // No connections yet
        assert_eq!(conn_count.load(Ordering::SeqCst), 0);

        // Discover a new TCP backend
        let tcp_addr = format!("{}:{}/test_endpoint", addr.ip(), addr.port());
        instance_tx
            .send(vec![Instance {
                component: "test".to_string(),
                endpoint: "test_ep".to_string(),
                namespace: "default".to_string(),
                instance_id: 1,
                transport: TransportType::Tcp(tcp_addr),
                device_type: None,
                request_plane_codec: None,
            }])
            .unwrap();

        // Give the warmup watcher time to process and connect
        tokio::time::sleep(Duration::from_millis(200)).await;

        // Should have pre-connected
        assert_eq!(
            conn_count.load(Ordering::SeqCst),
            1,
            "Warmup should have created 1 connection to the newly discovered backend"
        );

        // Pool should have the host entry
        assert!(
            pool.hosts.contains_key(&addr),
            "Pool should have a host entry for the warmed address"
        );

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_closed_connection_after_enqueue_fails_promptly() {
        let (addr, _conn_count) = spawn_echo_server().await;

        let mut conn = TcpConnection::connect(addr, Duration::from_secs(5), 10)
            .await
            .unwrap();
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        conn.post_enqueue_barrier = Some(barrier.clone());
        let conn = Arc::new(conn);

        let request = {
            let conn = conn.clone();
            tokio::spawn(async move {
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                tokio::time::timeout(
                    Duration::from_millis(200),
                    conn.send_request(Bytes::from("queued_after_close"), &headers),
                )
                .await
            })
        };

        // Wait until the request is enqueued, then simulate the writer entering
        // its terminal cleanup path before it can process the new item.
        barrier.wait().await;
        conn.closed.store(true, Ordering::Release);
        conn.healthy.store(false, Ordering::Relaxed);
        barrier.wait().await;

        let result = request.await.unwrap();
        assert!(
            result.is_ok(),
            "send_request should fail promptly instead of waiting for request_timeout"
        );
        let inner = result.unwrap();
        assert!(inner.is_err(), "closed connection should return an error");

        conn.writer_handle.abort();
        conn.reader_handle.abort();
    }

    #[tokio::test]
    async fn test_lockfree_submit_and_batch() {
        // Verify that concurrent submits to the same connection produce
        // batched writes (batch_size > 1) by checking that all requests
        // complete correctly even when submitted simultaneously.
        let (addr, conn_count) = spawn_echo_server().await;

        let config = TcpRequestConfig {
            request_timeout: Duration::from_secs(10),
            connect_timeout: Duration::from_secs(5),
            pool_size: 1,
            channel_buffer: 200,
        };
        let pool = Arc::new(TcpConnectionPool::new(config));

        // Force a single connection, then blast concurrent requests
        let conn = pool.get_connection(addr).await.unwrap();

        let mut handles = vec![];
        for i in 0..100 {
            let conn = conn.clone();
            handles.push(tokio::spawn(async move {
                let mut headers = Headers::new();
                headers.insert("x-endpoint-path".to_string(), "test".to_string());
                conn.send_request(Bytes::from(format!("batch_req_{}", i)), &headers)
                    .await
            }));
        }

        let mut ok_count = 0;
        for handle in handles {
            if handle.await.unwrap().is_ok() {
                ok_count += 1;
            }
        }

        assert_eq!(ok_count, 100, "All 100 concurrent requests should succeed");
        assert_eq!(
            conn_count.load(Ordering::SeqCst),
            1,
            "Should use only 1 connection"
        );
    }

    #[tokio::test]
    async fn configure_socket_leaves_buffer_sizes_alone() {
        let (addr, _) = spawn_echo_server().await;
        let stream = TcpStream::connect(addr).await.unwrap();
        let sock = socket2::SockRef::from(&stream);
        let send = sock.send_buffer_size().unwrap();
        let recv = sock.recv_buffer_size().unwrap();

        TcpConnection::configure_socket(&stream).unwrap();

        assert_eq!(sock.send_buffer_size().unwrap(), send);
        assert_eq!(sock.recv_buffer_size().unwrap(), recv);
    }
}
