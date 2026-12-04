// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in [`ModelSelector`](crate::ModelSelector) adapters covering
//! in-process routing, upstream gateway headers, external HTTP/JSON webhooks,
//! and Envoy `ext_proc` gRPC servers (such as NVIDIA Switchyard).

#[cfg(feature = "ext-proc")]
pub mod ext_proc;
pub mod header;
#[cfg(feature = "http")]
pub mod http;
pub mod static_map;

#[cfg(feature = "ext-proc")]
pub use ext_proc::{ExtProcModelSelector, ExtProcSelectorConfig};
pub use header::{DEFAULT_MODEL_HEADER, HeaderModelSelector, HeaderSelectorConfig};
#[cfg(feature = "http")]
pub use http::{HttpModelSelector, HttpSelectorConfig};
pub use static_map::{StaticModelSelector, StaticSelectorConfig};
