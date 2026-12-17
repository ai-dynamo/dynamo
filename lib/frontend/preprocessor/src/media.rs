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
pub(crate) use loader::MediaLoader;
pub use loader::{MediaFetchClient, check_media_url, is_policy_rejection, max_data_url_bytes};

pub use rdma::DecodedMediaData;

/// Tell the video decoder of a worker's card which engine's video loader to
/// stand in for, from the name the worker published
/// (`FRONTEND_VIDEO_LOADER_RUNTIME_KEY`). A worker that predates the key
/// publishes none, and gets vLLM's. A name this frontend does not know turns
/// video decoding off for the model: its video requests are refused, where
/// frames picked by another engine's rule would be accepted and wrong.
#[cfg(feature = "media-ffmpeg")]
pub(crate) fn set_video_loader(
    media_decoder: &mut dynamo_model_card::media_config::MediaDecoder,
    runtime_config: &dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig,
) {
    use dynamo_model_card::local_model::runtime_config::FRONTEND_VIDEO_LOADER_RUNTIME_KEY;
    use dynamo_model_card::media_config::VideoLoader;

    let Some(video) = media_decoder.video.as_mut() else {
        return;
    };
    match runtime_config.get_engine_specific::<VideoLoader>(FRONTEND_VIDEO_LOADER_RUNTIME_KEY) {
        Ok(loader) => video.loader = loader.unwrap_or_default(),
        Err(error) => {
            tracing::warn!(
                %error,
                name = ?runtime_config.runtime_data.get(FRONTEND_VIDEO_LOADER_RUNTIME_KEY),
                "the worker names a video loader this frontend does not know; \
                 frontend video decoding is off for this model"
            );
            media_decoder.video = None;
        }
    }
}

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
