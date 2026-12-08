// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot action-policy sessions.

use dynamo_runtime::pipeline::BidirectionalStreamingEngine;

pub use dynamo_frontend_protocols::types::experimental::actions::{
    ActionFrame, ActionFrameKind, ActionResponse,
};

/// A [`BidirectionalStreamingEngine`] for robot action policies: one stream per
/// client connection. The frontend forwards each client message as an
/// [`ActionFrame`] and writes each frame the engine yields back to the client.
/// The engine owns the protocol, so the frontend never decodes `data`.
pub type ActionBidirectionalEngine = BidirectionalStreamingEngine<ActionFrame, ActionResponse>;
