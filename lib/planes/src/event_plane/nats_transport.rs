// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! NATS transport implementation for the event plane.

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use futures::StreamExt;

use super::EventTransportKind;
use super::{EventTransportRx, EventTransportTx, WireStream};
use dynamo_transports::nats::Client;

pub struct NatsTransport {
    client: Option<Client>,
    publish_subject: Option<async_nats::Subject>,
}

impl NatsTransport {
    pub fn new(client: Option<Client>) -> Self {
        Self {
            client,
            publish_subject: None,
        }
    }

    pub fn new_publisher(client: Option<Client>, subject: String) -> Self {
        Self {
            client,
            publish_subject: Some(subject.into()),
        }
    }
}

#[async_trait]
impl EventTransportTx for NatsTransport {
    async fn publish(&self, subject: &str, envelope_bytes: Bytes) -> Result<()> {
        let subject = self
            .publish_subject
            .clone()
            .unwrap_or_else(|| subject.into());
        let Some(client) = &self.client else {
            // Approximate routing can run with event publishing disabled.
            tracing::trace!(target: "dynamo_runtime::transports::event_plane::nats_transport", "Skipping NATS publish (NATS not configured): {subject}");
            return Ok(());
        };
        Ok(client.client().publish(subject, envelope_bytes).await?)
    }

    fn kind(&self) -> EventTransportKind {
        EventTransportKind::Nats
    }
}

#[async_trait]
impl EventTransportRx for NatsTransport {
    async fn subscribe(&self, subject: &str) -> Result<WireStream> {
        let Some(client) = &self.client else {
            anyhow::bail!("KV router's EventSubscriber requires NATS");
        };
        let subscriber = client.client().subscribe(subject.to_string()).await?;

        let stream = subscriber.map(|msg| Ok(msg.payload));

        Ok(Box::pin(stream))
    }

    fn kind(&self) -> EventTransportKind {
        EventTransportKind::Nats
    }
}
