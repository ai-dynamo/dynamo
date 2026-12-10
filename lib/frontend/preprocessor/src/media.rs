// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;
mod decoders;
mod jpeg_turbo;
mod loader;
mod rdma;

pub use dynamo_error::http::{
    IMAGE_FETCH_FORBIDDEN_MESSAGE, IMAGE_FETCH_NOT_FOUND_MESSAGE, PUBLIC_MEDIA_MESSAGES,
};

use anyhow::{Context, Result};
use dynamo_protocols::types::ChatCompletionRequestMessageContentPartImage;

pub use common::EncodedMediaData;
pub use decoders::Decoder;
#[cfg(feature = "mm-routing")]
pub(crate) use decoders::image::exif_orientation;
pub(crate) use loader::MediaLoader;
pub use loader::max_data_url_bytes;
#[cfg(feature = "mm-routing")]
pub(crate) use loader::{MediaFetcherPolicy, is_policy_rejection, map_fetch_error};

pub use rdma::DecodedMediaData;

#[doc(hidden)]
pub fn libjpeg_turbo_available() -> bool {
    jpeg_turbo::available()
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
