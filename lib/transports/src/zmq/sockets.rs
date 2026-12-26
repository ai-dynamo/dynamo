// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PUB/SUB and PUSH/PULL socket constructors with the socket options Dynamo's raw ZMQ
//! publishers and listeners share.

use super::{MultipartMessage, ipv6_option_for};
use anyhow::{Context as _, Result};
use futures::StreamExt;
use tmq::{
    AsZmqSocket, Context, FromZmqSocket, Multipart, SocketBuilder,
    pull::{Pull, pull},
    subscribe::{Subscribe, subscribe},
};

#[cfg(any(test, feature = "testing"))]
pub type SharedPubSocket = std::sync::Arc<tokio::sync::Mutex<tmq::publish::Publish>>;
pub type SubSocket = Subscribe;
pub type PullSocket = Pull;

const ZMQ_RCVTIMEOUT_MS: i32 = 100;
#[cfg(any(test, feature = "testing"))]
const ZMQ_SNDTIMEOUT_MS: i32 = 0;
const ZMQ_RECONNECT_IVL_MS: i32 = 100;
const ZMQ_RECONNECT_IVL_MAX_MS: i32 = 5000;
const ZMQ_TCP_KEEPALIVE: i32 = 1;
const ZMQ_LINGER_MS: i32 = 0;

fn configure_common_builder<T>(builder: SocketBuilder<T>) -> SocketBuilder<T>
where
    T: tmq::FromZmqSocket<T>,
{
    builder
        .set_linger(ZMQ_LINGER_MS)
        .set_reconnect_ivl(ZMQ_RECONNECT_IVL_MS)
        .set_reconnect_ivl_max(ZMQ_RECONNECT_IVL_MAX_MS)
        .set_tcp_keepalive(ZMQ_TCP_KEEPALIVE)
}

fn configure_receive_builder<T>(builder: SocketBuilder<T>) -> SocketBuilder<T>
where
    T: tmq::FromZmqSocket<T>,
{
    configure_common_builder(builder).set_rcvtimeo(ZMQ_RCVTIMEOUT_MS)
}

#[cfg(any(test, feature = "testing"))]
fn configure_send_builder<T>(builder: SocketBuilder<T>) -> SocketBuilder<T>
where
    T: tmq::FromZmqSocket<T>,
{
    configure_common_builder(builder).set_sndtimeo(ZMQ_SNDTIMEOUT_MS)
}

/// Connect an existing socket to another peer with the address family of that endpoint.
pub fn connect_zmq_socket(socket: &impl AsZmqSocket, endpoint: &str) -> Result<()> {
    let ipv6 = ipv6_option_for(endpoint)?;
    let socket = socket.get_socket();
    // ZMQ snapshots this option per connection; keep hostname resolution on IPv4.
    socket
        .set_ipv6(ipv6)
        .with_context(|| format!("Failed to set ZMQ_IPV6 for {endpoint}"))?;
    socket
        .connect(endpoint)
        .with_context(|| format!("Failed to connect ZMQ socket to {endpoint}"))?;
    Ok(())
}

pub async fn connect_sub_socket(endpoint: &str, topic: Option<&str>) -> Result<SubSocket> {
    let ctx = Context::new();
    let socket = configure_receive_builder(subscribe(&ctx))
        .set_ipv6(ipv6_option_for(endpoint)?)
        .connect(endpoint)?
        .subscribe(topic.unwrap_or("").as_bytes())?;
    Ok(socket)
}

/// Lifecycle notifications for a single upstream peer, independent of application traffic.
pub struct SubMonitor(futures::stream::SelectAll<tmq::pair::Pair>);

pub enum SubConnectionEvent {
    HandshakeSucceeded,
    Disconnected,
}

impl SubMonitor {
    pub async fn next_event(&mut self) -> Result<SubConnectionEvent> {
        let message = self
            .0
            .next()
            .await
            .context("ZMQ subscriber monitor ended")??;
        // libzmq monitor v1 encodes a native-endian u16 event followed by an i32 value.
        let frame = message.iter().next().context("empty ZMQ monitor event")?;
        anyhow::ensure!(frame.len() >= 6, "short ZMQ monitor event");
        match u16::from_ne_bytes([frame[0], frame[1]]) {
            kind if kind == zmq::SocketEvent::HANDSHAKE_SUCCEEDED as u16 => {
                Ok(SubConnectionEvent::HandshakeSucceeded)
            }
            kind if kind == zmq::SocketEvent::DISCONNECTED as u16 => {
                Ok(SubConnectionEvent::Disconnected)
            }
            kind => anyhow::bail!("unexpected ZMQ subscriber monitor event {kind}"),
        }
    }
}

/// Heartbeats detect a dead connection even when the publisher has no events to send.
/// Keep the ordinary and replay SUB constructors unchanged for their existing users.
pub fn connect_heartbeat_sub_socket(
    endpoint: &str,
    topic: &str,
) -> Result<(SubSocket, SubMonitor)> {
    let ctx = Context::new();
    // tmq 0.5 lacks heartbeat setters. libzmq snapshots these options at connect time.
    let socket = ctx.socket(zmq::SUB)?;
    socket.set_linger(ZMQ_LINGER_MS)?;
    socket.set_reconnect_ivl(ZMQ_RECONNECT_IVL_MS)?;
    socket.set_reconnect_ivl_max(ZMQ_RECONNECT_IVL_MAX_MS)?;
    socket.set_tcp_keepalive(ZMQ_TCP_KEEPALIVE)?;
    socket.set_rcvtimeo(ZMQ_RCVTIMEOUT_MS)?;
    socket.set_ipv6(ipv6_option_for(endpoint)?)?;
    socket.set_heartbeat_ivl(5_000)?;
    socket.set_heartbeat_timeout(15_000)?;
    socket.set_heartbeat_ttl(15_000)?;

    let monitor_endpoint = "inproc://heartbeat-sub-monitor";
    socket.monitor(
        monitor_endpoint,
        zmq::SocketEvent::HANDSHAKE_SUCCEEDED as i32 | zmq::SocketEvent::DISCONNECTED as i32,
    )?;
    let monitor = tmq::pair(&ctx).set_linger(0).connect(monitor_endpoint)?;
    let sub = tmq::subscribe::SubscribeWithoutTopic::from_zmq_socket(socket)?
        .subscribe(topic.as_bytes())?;
    sub.get_socket().connect(endpoint)?;
    // Even for one stream, SelectAll only polls tmq after a wake. Otherwise every KV
    // batch would query libzmq for events on the idle monitor socket.
    Ok((sub, SubMonitor(futures::stream::select_all([monitor]))))
}

/// Connect using the ordinary SUB options plus connection notifications for replay recovery.
pub async fn connect_sub_socket_with_monitor(
    endpoint: &str,
    topic: &str,
) -> Result<(SubSocket, tmq::pair::Pair)> {
    let ctx = Context::new();
    let monitor_endpoint = "inproc://live-monitor";
    // Attach the monitor reader before connecting so the handshake event cannot be missed.
    let monitor = tmq::pair(&ctx).connect(monitor_endpoint)?;
    let socket = configure_receive_builder(subscribe(&ctx))
        .set_ipv6(ipv6_option_for(endpoint)?)
        .monitor(
            monitor_endpoint,
            zmq::SocketEvent::HANDSHAKE_SUCCEEDED as i32 | zmq::SocketEvent::DISCONNECTED as i32,
        )
        .connect(endpoint)?
        .subscribe(topic.as_bytes())?;
    Ok((socket, monitor))
}

#[cfg(any(test, feature = "testing"))]
pub async fn bind_pub_socket(endpoint: &str) -> Result<SharedPubSocket> {
    let ctx = Context::new();
    let socket = configure_send_builder(tmq::publish::publish(&ctx))
        .set_ipv6(ipv6_option_for(endpoint)?)
        .bind(endpoint)?;
    Ok(std::sync::Arc::new(tokio::sync::Mutex::new(socket)))
}

pub async fn bind_pull_socket(endpoint: &str) -> Result<PullSocket> {
    let ctx = Context::new();
    let socket = configure_receive_builder(pull(&ctx))
        .set_ipv6(ipv6_option_for(endpoint)?)
        .bind(endpoint)?;
    Ok(socket)
}

#[cfg(any(test, feature = "testing"))]
pub async fn connect_push_socket(endpoint: &str) -> Result<tmq::push::Push> {
    let ctx = Context::new();
    let socket = configure_send_builder(tmq::push::push(&ctx))
        .set_ipv6(ipv6_option_for(endpoint)?)
        .connect(endpoint)?;
    Ok(socket)
}

pub fn multipart_message(multipart: Multipart) -> MultipartMessage {
    multipart.into_iter().map(|frame| frame.to_vec()).collect()
}

#[cfg(any(test, feature = "testing"))]
pub async fn send_multipart<S>(
    socket: &std::sync::Arc<tokio::sync::Mutex<S>>,
    frames: MultipartMessage,
) -> Result<()>
where
    S: futures::Sink<Multipart, Error = tmq::TmqError> + Unpin,
{
    use futures::SinkExt as _;
    socket.lock().await.send(Multipart::from(frames)).await?;
    Ok(())
}

#[cfg(any(test, feature = "testing"))]
pub async fn send_multipart_direct<S>(socket: &mut S, frames: MultipartMessage) -> Result<()>
where
    S: futures::Sink<Multipart, Error = tmq::TmqError> + Unpin,
{
    use futures::SinkExt as _;
    socket.send(Multipart::from(frames)).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use tmq::AsZmqSocket;

    #[tokio::test]
    async fn heartbeats_are_opt_in_for_subscribers() {
        let publisher = bind_pub_socket("tcp://127.0.0.1:*").await.unwrap();
        let endpoint = publisher
            .lock()
            .await
            .get_socket()
            .get_last_endpoint()
            .unwrap()
            .unwrap();
        let (subscriber, _monitor) = connect_heartbeat_sub_socket(&endpoint, "").unwrap();
        let socket = subscriber.get_socket();
        assert_eq!(socket.get_heartbeat_ivl().unwrap(), 5_000);
        assert_eq!(socket.get_heartbeat_timeout().unwrap(), 15_000);
        assert_eq!(socket.get_heartbeat_ttl().unwrap(), 15_000);
        let ordinary = connect_sub_socket(&endpoint, None).await.unwrap();
        assert_eq!(ordinary.get_socket().get_heartbeat_ivl().unwrap(), 0);
    }

    #[tokio::test]
    async fn bracketed_ipv6_endpoints_connect() {
        if let Err(error) = std::net::TcpListener::bind("[::1]:0") {
            eprintln!("Skipping IPv6 ZMQ test: {error}");
            return;
        }
        let mut pull = bind_pull_socket("tcp://[::1]:*").await.unwrap();
        let endpoint = pull.get_socket().get_last_endpoint().unwrap().unwrap();
        let mut push = connect_push_socket(&endpoint).await.unwrap();

        send_multipart_direct(&mut push, vec![b"ipv6".to_vec()])
            .await
            .unwrap();
        let received = tokio::time::timeout(std::time::Duration::from_secs(5), pull.next())
            .await
            .expect("IPv6 PULL socket should receive the message")
            .unwrap()
            .unwrap();
        assert_eq!(multipart_message(received), vec![b"ipv6".to_vec()]);
    }

    #[tokio::test]
    async fn unbracketed_ipv6_endpoints_are_rejected() {
        let error = connect_sub_socket("tcp://::1:5555", None)
            .await
            .err()
            .expect("unbracketed IPv6 endpoint should be rejected");
        assert!(
            error
                .to_string()
                .contains("IPv6 addresses must be bracketed"),
            "{error}"
        );
    }
}
