// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral publication boundary for Pool Relay state.

pub(super) mod cbi1;
mod codec;
mod hub;
mod source;
mod stream;

pub(crate) use codec::{PublicationFrame, PublicationFrameKind};
pub(crate) use source::{PublicationError, PublicationErrorKind, RelayPublicationSource};
pub(crate) use stream::PoolPublicationStream;

pub(super) use cbi1::MAX_BUCKET_COUNT;
pub(super) use hub::{
    PublicationHub, PublicationHubConfig, PublicationHubError, PublicationHubSubscription,
    TerminalFailure, publication_lease,
};
pub(super) use source::{
    DEFAULT_ACTIVE_POOL_STREAMS, DEFAULT_SNAPSHOT_ENCODING_CONCURRENCY,
    DEFAULT_SNAPSHOT_PROGRESS_TIMEOUT, RegistryPublicationSource,
};
