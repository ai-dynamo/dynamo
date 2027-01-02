// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The connection interface: the one interface between Dynamo and an inference engine that runs
//! as a service of its own (DEP ai-dynamo/dynamo#21063).
//!
//! The engine is a service. A plugin connects to it. The connection lists entries. Each entry
//! serves one model through one call.
//!
//! ```text
//!   host ── connect(target) ──> EnginePlugin
//!                                   │
//!                                   └─> EngineConnection ── entries() ──> Entry, Entry, ...
//!                                         lost()                            │
//!                                         close()                           ├─ Description (shapes)
//!                                                                           ├─ readiness, loras
//!                                                                           ├─ kv_events, load
//!                                                                           ├─ controls, canary
//!                                                                           └─ EntryServing
//!                                                                                Serving<P>::call
//! ```
//!
//! - [`EnginePlugin`]: one object for each engine type. It lives as long as the host.
//! - [`EngineConnection`]: one connection to one engine. [`lost`](EngineConnection::lost)
//!   resolves when what `connect` reported can be stale; [`close`](EngineConnection::close)
//!   closes the client and never stops the engine.
//! - [`Entry`]: one model on one payload, with its [`Description`] and its optional parts.
//! - [`Serving`]: the one serving trait. A head and a stream go in; a head and a stream come
//!   out. The payload ([`Tokens`], [`Frames`] or [`Json`]) sets the types of a call; the
//!   [`Shapes`] of the description say how many items go in and come out.
//!
//! The host owns the loop: connect, register each entry, serve, hold an entry while its
//! readiness is false, withdraw each entry after a loss, close, and connect again. The sidecar
//! host connects again when its supervisor starts the process again. A plugin has no reconnect
//! code.
//!
//! # What a host serves
//!
//! This module has the three payloads, the call shapes and each optional part of the design. A
//! host can serve a part of it. Its capability report gives each function of an entry, on or
//! off, with the reason. No host serves the interface yet: an engine crate implements the engine
//! traits of [`crate::engine`] as before.
//!
//! The module `demo`, with the `testing` feature, is a whole plugin for a small engine, with each
//! payload, each shape and each part. Its tests drive it as a host does.
//!
//! # Stability
//!
//! Experimental: Dynamo can change or remove any item here in any release, with no
//! deprecation period. See [`crate::experimental`].

#[cfg(any(test, feature = "testing"))]
pub mod demo;
mod engine_connection;
mod entry;
mod parts;
mod payload;
mod plugin;
mod serving;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use engine_connection::{EngineConnection, EntryList};
pub use entry::{
    Canary, Description, Entry, EntryServing, FramesDescription, ModelRule, Operation, ReleaseRule,
    Shapes, StreamShape, TokenDescription,
};
pub use parts::{
    ControlHandler, ControlInfo, ControlKind, Controls, LoadSource, LoadStream, LoraAdapter,
    MetricsText,
};
pub use payload::{
    Frame, FrameHead, FrameKind, FrameReplyHead, Frames, Json, JsonHead, Payload, TokenHead,
    TokenInput, Tokens,
};
pub use plugin::{DEFAULT_CONNECT_TIMEOUT, EnginePlugin, EngineTarget, HostKind};
pub use serving::{AbortSlot, CallContext, ItemStream, ReplyStream, Serving};

pub use crate::engine::{ComponentSnapshot, KvEventSource, LLMEngineOutput, PreprocessedRequest};
