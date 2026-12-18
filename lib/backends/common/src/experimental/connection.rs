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
//!                                         close()                           ├─ Description
//!                                                                           ├─ readiness
//!                                                                           ├─ kv_events, canary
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
//!   out. The payload ([`Tokens`]) sets the types of a call, not the number of items.
//!
//! The host owns the loop: connect, register each entry, serve, hold an entry while its
//! readiness is false, withdraw each entry after a loss, close, and connect again. A plugin has
//! no reconnect code.
//!
//! # What is here, and what comes later
//!
//! This module has the types of the interface with the tokens payload. The frames payload, the
//! JSON payload and the optional parts load, controls and LoRA adapters join [`Entry`] and
//! [`EntryServing`] (both are `non_exhaustive`) when a host serves them. Until then, an engine
//! crate implements the engine traits of [`crate::engine`] as before.
//!
//! # Stability
//!
//! Experimental: Dynamo can change or remove any item here in any release, with no
//! deprecation period. See [`crate::experimental`].

mod engine_connection;
mod entry;
mod payload;
mod plugin;
mod serving;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use engine_connection::{EngineConnection, EntryList};
pub use entry::{Canary, Description, Entry, EntryServing, ReleaseRule, TokenDescription};
pub use payload::{Payload, TokenHead, TokenInput, Tokens};
pub use plugin::{DEFAULT_CONNECT_TIMEOUT, EnginePlugin, EngineTarget, HostKind};
pub use serving::{AbortSlot, CallContext, ItemStream, ReplyStream, Serving};

pub use crate::engine::{KvEventSource, LLMEngineOutput, PreprocessedRequest};
