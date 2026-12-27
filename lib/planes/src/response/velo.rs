// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Velo stream opening handshake.

use dynamo_transports::velo::ResponseTransport;
use serde::{Deserialize, Serialize};
use velo::{
    InstanceId,
    streaming::{StreamAnchorHandle, control::StreamOpenTicket},
};

pub const TRANSPORT_NAME: &str = "velo_response";

/// A worker reports a version mismatch over the stream it opens, so later
/// versions must keep `ResponseAddress`'s `version`, `peer_id`,
/// `peer_address`, `anchor` and `ticket` decodable.
pub const VERSION: u32 = 4;

/// The frontend's response endpoint, carried in every request.
#[derive(Serialize, Deserialize)]
pub struct ResponseAddress<'a> {
    pub version: u32,
    pub transport: ResponseTransport,
    pub peer_id: InstanceId,
    /// Base64 of the frontend's `WorkerAddress`, decoded only for a frontend
    /// the worker has not prepared.
    pub peer_address: &'a str,
    pub anchor: StreamAnchorHandle,
    pub ticket: StreamOpenTicket,
}
