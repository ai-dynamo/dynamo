// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo transport selection and multiplexed connections.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{net::SocketAddr, sync::Arc, time::Duration};
use velo::{
    Velo,
    streaming::{AutoFlush, FlushPolicy, MuxConfig},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseTransport {
    Tcp,
    Ucx,
}

/// Per-stream credit. A larger window lets busy streams delay a new stream's
/// first token on the shared connection.
const RESPONSE_CREDIT_WINDOW: u32 = 32;

/// TCP lanes to each frontend. The frontend reads each lane on its own task,
/// so a single lane limits a busy worker's throughput.
const RESPONSE_TCP_LANES: u16 = 4;

/// Per-stream heartbeat, in place of Velo's 5 s. Velo does not report a closed
/// connection to its streams, so a frontend sees a lost worker only after
/// three to four missed heartbeats.
const RESPONSE_HEARTBEAT_MS: u64 = 1_000;

/// Reads the setting `name`, or returns `default` when it is unset.
fn env_setting<T>(
    name: &str,
    default: T,
    expected: &str,
    parse: impl FnOnce(&str) -> Option<T>,
) -> Result<T> {
    match std::env::var(name) {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Ok(value) => parse(&value).ok_or_else(|| anyhow::anyhow!("{name} must be {expected}")),
        Err(error) => bail!("{name}: {error}"),
    }
}

pub fn response_heartbeat() -> Result<Duration> {
    env_setting(
        crate::config::environment_names::response_plane::DYN_VELO_RESPONSE_HEARTBEAT_MS,
        RESPONSE_HEARTBEAT_MS,
        "a positive integer in milliseconds",
        |value| value.parse().ok().filter(|ms| *ms > 0),
    )
    .map(Duration::from_millis)
}

pub fn response_mux_config() -> Result<MuxConfig> {
    let batch_ms: u64 = env_setting(
        crate::config::environment_names::response_plane::DYN_VELO_RESPONSE_BATCH_MS,
        2,
        "a non-negative integer in milliseconds",
        |value| value.parse().ok(),
    )?;
    Ok(MuxConfig {
        enabled: true,
        initial_credit: RESPONSE_CREDIT_WINDOW,
        flush_policy: FlushPolicy::Auto(AutoFlush {
            on_admission: batch_ms == 0,
            max_linger: (batch_ms != 0).then(|| Duration::from_millis(batch_ms)),
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// The `DYN_TCP_TLS_*` settings present in this process.
pub fn tcp_tls_settings() -> Vec<&'static str> {
    use crate::config::environment_names::tcp_response_stream::tls::*;

    [
        DYN_TCP_TLS_CERT_PATH,
        DYN_TCP_TLS_KEY_PATH,
        DYN_TCP_TLS_CA_CERT_PATH,
        DYN_TCP_TLS_CLIENT_CERT_PATH,
        DYN_TCP_TLS_CLIENT_KEY_PATH,
        DYN_TCP_TLS_CLIENT_CA_CERT_PATH,
    ]
    .into_iter()
    .filter(|name| std::env::var_os(name).is_some())
    .chain(crate::config::env_is_truthy(DYN_TCP_TLS_INSECURE).then_some(DYN_TCP_TLS_INSECURE))
    .collect()
}

/// Velo has no TLS, so refuse to build a service while TLS is configured
/// for the TCP planes. A runtime with TLS settings never selects Velo, so
/// this is reached only when a frontend asks such a worker for Velo.
pub fn reject_tls_settings() -> Result<()> {
    let set = tcp_tls_settings();
    ensure!(
        set.is_empty(),
        "the Velo response plane has no TLS, but {} is set; unset it or use DYN_RESPONSE_PLANE=tcp",
        set.join(", ")
    );
    Ok(())
}

pub fn response_port() -> Result<u16> {
    env_setting(
        crate::config::environment_names::response_plane::DYN_VELO_RESPONSE_PORT,
        0,
        "a port number from 0 to 65535",
        |value| value.parse().ok(),
    )
}

fn tcp_transport(address: SocketAddr) -> Result<velo::transports::tcp::TcpTransport> {
    velo::transports::tcp::TcpTransportBuilder::new()
        .bind_addr(address)
        .lanes(RESPONSE_TCP_LANES)
        .build()
}

impl ResponseTransport {
    pub fn configured() -> Result<Self> {
        env_setting(
            crate::config::environment_names::response_plane::DYN_VELO_RESPONSE_TRANSPORT,
            Self::Tcp,
            "tcp or ucx",
            |value| match value {
                "tcp" => Some(Self::Tcp),
                "ucx" => Some(Self::Ucx),
                _ => None,
            },
        )
    }
}

pub async fn open(
    transport: ResponseTransport,
    address: SocketAddr,
    metrics: Arc<velo::VeloMetrics>,
) -> Result<Velo> {
    reject_tls_settings()?;
    let mut builder = Velo::builder()
        .metrics(metrics)
        .mux_only()
        .messenger_mux(response_mux_config()?)?;
    if transport == ResponseTransport::Ucx {
        // Added first, so Velo prefers UCX for every peer that has it.
        #[cfg(all(target_os = "linux", feature = "velo-ucx"))]
        {
            builder = builder.add_transport(Arc::new(
                velo::transports::ucx::UcxTransportBuilder::new().build()?,
            ));
        }
        #[cfg(not(all(target_os = "linux", feature = "velo-ucx")))]
        bail!("Velo UCX responses require a Linux build with the velo-ucx feature");
    }
    // Every service also has TCP, so a worker configured for another
    // transport can still open the stream and report the mismatch.
    builder = builder.add_transport(Arc::new(tcp_transport(address)?));
    builder.build().await
}
