// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;
mod decoders;
mod loader;
mod rdma;

/// Client-safe image download failures, also used by the Python error bridge.
pub const IMAGE_FETCH_FORBIDDEN_MESSAGE: &str = "Image download returned HTTP 403. Refresh the URL or access permissions, or resend the image data before retrying.";
/// Client-safe recovery advice for a missing image.
pub const IMAGE_FETCH_NOT_FOUND_MESSAGE: &str = "Image download returned HTTP 404. Verify the image URL or resend the image data before retrying.";

use anyhow::{Context, Result};
use dynamo_protocols::types::ChatCompletionRequestMessageContentPartImage;

pub use common::EncodedMediaData;
pub use decoders::Decoder;
#[cfg(feature = "mm-routing")]
pub(crate) use decoders::image::exif_orientation;
pub use loader::MediaFetcherPolicy;
pub(crate) use loader::MediaLoader;
pub use loader::max_data_url_bytes;
#[cfg(feature = "mm-routing")]
pub(crate) use loader::{is_policy_rejection, map_fetch_error};

pub use rdma::DecodedMediaData;

/// Always `true`: `dynamo-multimodal` links libjpeg-turbo into the build. Kept for callers of
/// the check from the time when the frontend loaded the system's libturbojpeg at run time.
#[doc(hidden)]
pub fn libjpeg_turbo_available() -> bool {
    true
}

pub(super) fn require_image_url(
    part: &ChatCompletionRequestMessageContentPartImage,
) -> Result<&url::Url> {
    Ok(&part
        .image_url
        .as_ref()
        .context(
            "Cannot decode an image content part without a URL; UUID-only parts must be resolved by the backend cache",
        )?
        .url)
}
