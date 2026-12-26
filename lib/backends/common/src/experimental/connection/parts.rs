// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The optional parts of an entry that the host serves beside the calls: the LoRA list, the
//! load and the controls.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;

use crate::engine::ComponentSnapshot;
use crate::error::DynamoError;

/// A LoRA adapter that the engine has now. The host publishes one model card for it, under the
/// entry.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct LoraAdapter {
    /// The name of the adapter. Clients use it as the model name.
    pub name: String,
    /// The data of the model card of the adapter.
    pub card: HashMap<String, serde_json::Value>,
}

impl LoraAdapter {
    /// An adapter with a name and no card data.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            card: HashMap::new(),
        }
    }

    pub fn with_card(mut self, card: HashMap<String, serde_json::Value>) -> Self {
        self.card = card;
        self
    }
}

/// The load values of an entry, as the plugin pushes them: one value each time the load of a
/// rank changes.
pub type LoadStream = BoxStream<'static, ComponentSnapshot>;

/// Gives the metrics of the engine in the Prometheus text format. The host calls it at each
/// scrape, so it must not block.
pub type MetricsText = Arc<dyn Fn() -> String + Send + Sync + 'static>;

/// The load that the engine reports. With no load source the host counts the calls in flight.
#[non_exhaustive]
pub struct LoadSource {
    /// The data-parallel ranks that the stream has values for. They do not change for the life
    /// of the connection.
    pub dp_ranks: Vec<u32>,
    /// The values. The plugin pushes; the host reads until the stream or the connection ends.
    /// A host that does not serve the load drops the stream, so a failed send to it must not
    /// stop the plugin.
    pub values: LoadStream,
    /// The metrics text of the engine. The host adds it to its own metrics.
    pub metrics_text: Option<MetricsText>,
}

impl LoadSource {
    /// A load source for `dp_ranks`, with no metrics text.
    pub fn new(dp_ranks: Vec<u32>, values: LoadStream) -> Self {
        Self {
            dp_ranks,
            values,
            metrics_text: None,
        }
    }

    pub fn with_metrics_text(mut self, metrics_text: MetricsText) -> Self {
        self.metrics_text = Some(metrics_text);
        self
    }
}

/// What the host does around a control. The reserved names have fixed kinds: `sleep` and
/// `pause` are [`HoldBefore`](Self::HoldBefore), `wake` and `resume` are
/// [`ResumeAfter`](Self::ResumeAfter). Each other name has the kind that the engine declares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ControlKind {
    /// A pause, a sleep, a memory release: the host holds each entry of the engine before it
    /// applies the control.
    HoldBefore,
    /// A resume, a wake: the host ends the hold after the control, when the engine serves.
    ResumeAfter,
    /// The control does not change what the engine serves: the host only applies it.
    Plain,
}

impl std::fmt::Display for ControlKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            ControlKind::HoldBefore => "hold-before",
            ControlKind::ResumeAfter => "resume-after",
            ControlKind::Plain => "plain",
        })
    }
}

/// One control of an engine: its name, which is a part of its route, and its kind.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ControlInfo {
    /// The name of the control, for example `sleep`.
    pub name: String,
    /// What the host does before and after the control.
    pub kind: ControlKind,
}

impl ControlInfo {
    pub fn new(name: impl Into<String>, kind: ControlKind) -> Self {
        Self {
            name: name.into(),
            kind,
        }
    }
}

/// Runs the controls and the updates of an engine. The host calls it from its control routes.
#[async_trait]
pub trait ControlHandler: Send + Sync + 'static {
    /// Check the body of the control `name` and change nothing. The host calls it before it
    /// holds an entry, so that a bad request starts no hold.
    async fn validate(&self, name: &str, body: &serde_json::Value) -> Result<(), DynamoError>;

    /// Run the control `name`. The host gives the result to the caller of the route.
    async fn apply(
        &self,
        name: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError>;

    /// Run the update `name`, for example a LoRA load. The host holds no entry for an update.
    async fn update(
        &self,
        name: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError>;
}

/// The controls and the updates of an engine. The host serves a route for each listed name and
/// owns the order of a hold.
#[derive(Clone)]
#[non_exhaustive]
pub struct Controls {
    /// The controls, each with its kind.
    pub controls: Vec<ControlInfo>,
    pub updates: Vec<String>,
    pub handler: Arc<dyn ControlHandler>,
}

impl Controls {
    /// Controls that `handler` runs, with no control and no update listed yet.
    pub fn new(handler: Arc<dyn ControlHandler>) -> Self {
        Self {
            controls: Vec::new(),
            updates: Vec::new(),
            handler,
        }
    }

    pub fn with_controls(mut self, controls: Vec<ControlInfo>) -> Self {
        self.controls = controls;
        self
    }

    pub fn with_updates(mut self, updates: Vec<String>) -> Self {
        self.updates = updates;
        self
    }
}

impl std::fmt::Debug for Controls {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Controls")
            .field("controls", &self.controls)
            .field("updates", &self.updates)
            .finish_non_exhaustive()
    }
}
