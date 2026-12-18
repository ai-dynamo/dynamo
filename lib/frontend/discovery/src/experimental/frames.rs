// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routed exchanges of opaque frames.

use dynamo_runtime::pipeline::BidirectionalStreamingEngine;

pub use dynamo_frontend_protocols::types::experimental::frames::{
    Frame, FrameKind, FrameResponse, RequestItem, ResponseItem,
};

/// The frontend exchanges frames with this engine for the lifetime of a request
/// or session. The engine can route a whole session or individual messages.
pub type FrameStreamEngine = BidirectionalStreamingEngine<RequestItem, ResponseItem>;
