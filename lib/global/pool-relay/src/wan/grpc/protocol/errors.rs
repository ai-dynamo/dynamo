// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic::{Code, Status, metadata::MetadataValue};

use super::RelayErrorReason;

pub(crate) const RELAY_ERROR_REASON_HEADER: &str = "kv-relay-error-reason";

impl RelayErrorReason {
    pub(crate) fn status(self, message: impl Into<String>) -> Status {
        let code = match self {
            Self::ContractMismatch
            | Self::ProducerChanged
            | Self::InvalidPublication
            | Self::UnsupportedFeature => Code::FailedPrecondition,
            Self::InvalidRequest => Code::InvalidArgument,
            Self::PoolNotFound => Code::NotFound,
            Self::ResourceLimit | Self::SubscriberLagged | Self::SnapshotProgressTimeout => {
                Code::ResourceExhausted
            }
            Self::PublicationUnavailable => Code::Unavailable,
            Self::Internal | Self::Unspecified => Code::Internal,
        };
        let mut status = Status::new(code, message);
        // Protobuf enum names contain only ASCII identifier characters.
        status.metadata_mut().insert(
            RELAY_ERROR_REASON_HEADER,
            MetadataValue::from_static(self.as_str_name()),
        );
        status
    }
}
