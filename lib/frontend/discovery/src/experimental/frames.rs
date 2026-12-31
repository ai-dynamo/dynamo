// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Routed exchanges of opaque frames.

use dynamo_runtime::pipeline::BidirectionalStreamingEngine;

pub use dynamo_frontend_protocols::types::experimental::frames::{Frame, FrameKind, FrameResponse};

/// One routed stream for an HTTP exchange or WebSocket session.
pub type FrameStreamEngine = BidirectionalStreamingEngine<Frame, FrameResponse>;
