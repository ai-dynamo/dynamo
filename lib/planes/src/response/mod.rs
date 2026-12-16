// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response registration, cancellation and transport selection.

pub mod quic;
pub mod tcp;
pub mod velo;
use crate::RegisteredStream;
use anyhow::Result;
use async_trait::async_trait;
use std::sync::{Arc, OnceLock};

static RESPONSE_PLANE_MODE: OnceLock<ResponsePlaneMode> = OnceLock::new();

/// Process-wide response transport. Frontends and workers must use the same mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ResponsePlaneMode {
    #[default]
    Tcp,
    Quic,
    Velo,
}

impl ResponsePlaneMode {
    pub fn configured() -> Result<Self> {
        if let Some(mode) = RESPONSE_PLANE_MODE.get() {
            return Ok(*mode);
        }
        use dynamo_env_names::response_plane::DYN_RESPONSE_PLANE;
        let value = std::env::var(DYN_RESPONSE_PLANE).ok();
        let tls_settings = dynamo_transports::velo::tcp_tls_settings();
        let mode = Self::from_config_value(value.as_deref())?.tcp_if_tls_set(&tls_settings);
        Ok(*RESPONSE_PLANE_MODE.get_or_init(|| {
            if Self::default_change_applies(value.as_deref(), &tls_settings) {
                tracing::warn!(
                    "The default response plane changes from tcp to velo in Dynamo v2.0.0. \
                     {DYN_RESPONSE_PLANE} is unset, so this process uses tcp. To keep tcp, \
                     set {DYN_RESPONSE_PLANE}=tcp (or --response-plane tcp) on frontends and \
                     workers; to switch now, set it to velo on both."
                );
            }
            mode
        }))
    }

    /// Whether this process uses the tcp default that becomes velo in v2.0.0.
    /// Under TLS the new default falls back to tcp, so nothing changes there.
    pub fn default_change_applies(value: Option<&str>, tls_settings: &[&str]) -> bool {
        value.is_none() && tls_settings.is_empty()
    }

    pub fn from_config_value(value: Option<&str>) -> Result<Self> {
        match value {
            None => Ok(Self::default()),
            Some("tcp") => Ok(Self::Tcp),
            Some("quic") => Ok(Self::Quic),
            Some("velo") => Ok(Self::Velo),
            Some(other) => anyhow::bail!(
                "invalid {} value '{other}'; expected 'tcp', 'quic', or 'velo'",
                dynamo_env_names::response_plane::DYN_RESPONSE_PLANE
            ),
        }
    }

    /// Velo has no TLS, so a Velo selection gives way to tcp while any
    /// `DYN_TCP_TLS_*` setting is present.
    pub fn tcp_under_tls(self) -> Self {
        self.tcp_if_tls_set(&dynamo_transports::velo::tcp_tls_settings())
    }

    pub fn tcp_if_tls_set(self, tls_settings: &[&str]) -> Self {
        if self != Self::Velo || tls_settings.is_empty() {
            return self;
        }
        // A process can build many runtimes, so warn once.
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "{} is set and the Velo response plane has no TLS; using the tcp response plane",
                tls_settings.join(", ")
            );
        });
        Self::Tcp
    }

    pub fn from_transport_name(transport: &str) -> Result<Self> {
        match transport {
            "tcp_server" => Ok(Self::Tcp),
            quic::TRANSPORT_NAME => Ok(Self::Quic),
            velo::TRANSPORT_NAME => Ok(Self::Velo),
            other => anyhow::bail!("unsupported response transport '{other}'"),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Tcp => "tcp",
            Self::Quic => "quic",
            Self::Velo => "velo",
        }
    }
}

/// A response plane that registers each response stream by id and leaves any
/// request stream to the TCP callback server. QUIC and Velo work this way.
#[async_trait]
pub trait RegisteredResponsePlane<C, S>: Send + Sync {
    /// QUIC ignores `defer_cancellation_until_prologue`.
    fn register_stream(
        self: Arc<Self>,
        context: C,
        defer_cancellation_until_prologue: bool,
    ) -> Result<RegisteredStream<S>>;

    /// Link a registration to its worker. Returns `false` and cancels the
    /// registration when discovery has just removed that worker.
    async fn associate_instance(
        &self,
        registration_id: uuid::Uuid,
        instance: &crate::EndpointInstanceId,
    ) -> bool;

    async fn cancel_response(&self, registration_id: uuid::Uuid);

    /// Cancel every registration linked to `instance` and tombstone it.
    async fn cancel_instance_streams(&self, instance: &crate::EndpointInstanceId) -> usize;

    async fn clear_instance_tombstone(&self, instance: &crate::EndpointInstanceId);
}
