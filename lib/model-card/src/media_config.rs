// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Media decoder and fetcher configuration a model deployment card carries.
//!
//! These are settings only. Decoding lives with the frontend media loader. URL
//! policy enforcement and the HTTP client live in `dynamo-multimodal`
//! (`fetch::MediaFetcher`), which the loader builds from these values.

use std::collections::HashSet;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

pub const DEFAULT_IMAGE_MAX_ALLOC: u64 = 128 * 1024 * 1024; // 128 MB

/// Image decoder limits - can only be set via server config, not runtime kwargs.
#[derive(Clone, Debug, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageDecoderLimits {
    #[serde(default)]
    pub max_image_width: Option<u32>,
    #[serde(default)]
    pub max_image_height: Option<u32>,
    /// Maximum allowed total allocation of the decoder in bytes
    #[serde(default)]
    pub max_alloc: Option<u64>,
}

impl Default for ImageDecoderLimits {
    fn default() -> Self {
        Self {
            max_image_width: None,
            max_image_height: None,
            max_alloc: Some(DEFAULT_IMAGE_MAX_ALLOC),
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ImageDecoder {
    #[serde(default)]
    pub limits: ImageDecoderLimits,
    /// Copied from [`MediaDecoder::apply_exif_orientation`] by the media loader.
    #[serde(skip)]
    #[schema(ignore)]
    pub apply_exif_orientation: bool,
    /// Copied from [`MediaDecoder::exif_sources`] by the media loader.
    #[serde(skip)]
    #[schema(ignore)]
    pub exif_sources: ExifSources,
}

/// The EXIF data that gives the orientation of an image when
/// [`MediaDecoder::apply_exif_orientation`] is on. A worker names the set
/// that the image loader of its engine reads, and the frontend reads the same
/// set with `dynamo-multimodal`, whose `image::decode::ExifSources` says for
/// each image format what a set holds. The name in a card and in the Python
/// binding is the variant in snake case: `vllm_rs`, `pillow`.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Serialize,
    Deserialize,
    ToSchema,
    strum::Display,
    strum::EnumString,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub enum ExifSources {
    /// What vllm-rs reads, the Rust frontend that vLLM ships. It is also the
    /// set of a card that names none, so a card written before this field
    /// existed keeps the turn it had.
    #[default]
    VllmRs,
    /// What Pillow's `ImageOps.exif_transpose` reads. vLLM's Python image
    /// loader turns an image with it, so a Python vLLM worker names this set.
    /// Beyond `VllmRs` it reads a PNG `eXIf` chunk after the pixel data, the
    /// last of several `eXIf` chunks, the legacy PNG `Raw profile type exif`
    /// text chunk, and a PNG or WebP EXIF block that starts with `Exif\0\0`;
    /// of several JPEG EXIF segments, the first with a TIFF block decides,
    /// not the last. When the EXIF data holds no orientation, it reads
    /// `tiff:Orientation` of an XMP packet. A PNG whose XMP packet is
    /// compressed is refused: Pillow reads the packet, and
    /// `dynamo-multimodal` does not.
    Pillow,
}

impl ExifSources {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

#[cfg(feature = "media-video")]
const DEFAULT_VIDEO_MAX_ALLOC: u64 = 512 * 1024 * 1024; // 512 MB

#[cfg(feature = "media-video")]
#[derive(Clone, Debug, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoDecoderLimits {
    /// Maximum allowed total allocation of decoded frames in bytes
    #[serde(default)]
    pub max_alloc: Option<u64>,
}

#[cfg(feature = "media-video")]
impl Default for VideoDecoderLimits {
    fn default() -> Self {
        Self {
            max_alloc: Some(DEFAULT_VIDEO_MAX_ALLOC),
        }
    }
}

/// The engine whose own video loader the frontend stands in for when it
/// decodes a video. A worker names it under
/// [`FRONTEND_VIDEO_LOADER_RUNTIME_KEY`](crate::local_model::runtime_config::FRONTEND_VIDEO_LOADER_RUNTIME_KEY).
#[cfg(feature = "media-video")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoLoader {
    /// vLLM's default video loader, on OpenCV.
    #[default]
    Vllm,
    /// SGLang's video loader, on torchcodec. It hands the whole clip to the
    /// model's processor and has no partial result.
    Sglang,
}

/// Frontend video decoding options: a worker's on its model card, or a
/// request's in `media_io_kwargs["video"]`.
///
/// The frontend keeps the frames that the worker's engine would keep with its
/// own video loader ([`VideoLoader`]). For vLLM, `fps` and `num_frames` are
/// the keys of vLLM's `media_io_kwargs["video"]` and are read as its default
/// loader reads them: both are upper bounds, both may be set, `num_frames` is
/// 32 when nobody sets it, and a request's options merge into the worker's as
/// vLLM merges them. SGLang's loader takes no options: the frontend sends the
/// whole clip unless an option bounds it, and a request's options replace the
/// worker's.
#[cfg(feature = "media-video")]
#[derive(Clone, Debug, Default, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoDecoder {
    #[serde(default)]
    pub limits: VideoDecoderLimits,

    /// Keep at most this many frames per second of video.
    #[serde(default)]
    pub fps: Option<f64>,
    /// Keep at most this many frames. Deprecated: Dynamo's older name for
    /// `num_frames`, which no engine loader reads. With both set, the lower
    /// one holds.
    #[serde(default)]
    pub max_frames: Option<u64>,
    /// Keep at most this many frames, spread evenly over the clip. `0` keeps
    /// every frame.
    #[serde(default)]
    pub num_frames: Option<u64>,
    /// Fail when a frame fails to decode. Off, the frames that decoded are
    /// kept, as vLLM's default loader keeps the frames it could read. No
    /// effect for SGLang, whose loader always fails.
    #[serde(default)]
    pub strict: bool,

    /// The engine loader to stand in for. Set by the frontend from the
    /// worker's runtime data; never part of a card or a request.
    #[serde(skip)]
    #[schema(ignore)]
    pub loader: VideoLoader,

    /// The worker's own options, when a request's options took their place
    /// in this struct: the engine's loader merges the two maps itself. Set by
    /// the frontend's media loader; never part of a card or a request.
    #[serde(skip)]
    #[schema(ignore)]
    pub deployment: Option<Box<VideoDecoder>>,
}

/// Media decoder configuration.
/// Used both for MDC server config and runtime `media_io_kwargs`.
/// When used at runtime, limits are enforced from MDC and cannot be overridden.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize, ToSchema)]
pub struct MediaDecoder {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image: Option<ImageDecoder>,
    #[cfg(feature = "media-video")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoDecoder>,
    // TODO: audio decoder
    /// Rotate by the EXIF orientation tag, read from the EXIF data that `exif_sources` names.
    /// Not in `image`: older frontends reject unknown `image` fields but ignore them here.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub apply_exif_orientation: bool,
    /// The EXIF data that `apply_exif_orientation` reads. No effect without it.
    ///
    /// Not in `image`, for the same reason. A card that does not hold the field means
    /// [`ExifSources::VllmRs`], and the default is not written to a card. So a frontend reads
    /// the card of a worker that predates the field as before, and a frontend that predates
    /// the field ignores it and reads `VllmRs`, which is the only set it has.
    #[serde(default, skip_serializing_if = "ExifSources::is_default")]
    pub exif_sources: ExifSources,
}

impl MediaDecoder {
    pub fn configure_image_decoder(&mut self) {
        if let Some(image) = &mut self.image {
            image.apply_exif_orientation = self.apply_exif_orientation;
            image.exif_sources = self.exif_sources;
        }
    }
}

const DEFAULT_HTTP_USER_AGENT: &str = "dynamo-ai/dynamo";
const DEFAULT_HTTP_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MediaFetcher {
    pub user_agent: String,
    pub allow_direct_ip: bool,
    pub allow_direct_port: bool,
    /// When `false` (default), reject URLs that target blocked locations:
    /// an IP literal in a blocked range, a blocked hostname or name suffix
    /// (e.g. `localhost` / `metadata.google.internal` / `.internal`), or a
    /// hostname that DNS-resolves to a blocked IP. The lists are in
    /// `dynamo-multimodal` (`fetch`). The name reads "IP" but
    /// semantically this is a single "allow internal / on-prem targets"
    /// switch that covers both IP and hostname blocklists together: real
    /// on-prem deployments need both at once (private CIDRs *and*
    /// internal service names), and splitting them would give no useful
    /// config while doubling the footgun surface. **Never** set on
    /// anything public-facing.
    pub allow_private_ips: bool,
    pub allowed_media_domains: Option<HashSet<String>>,
    pub timeout: Option<Duration>,
    /// When `false`, reject every `http(s)://` URL; only `data:` URLs pass.
    #[serde(default = "default_allow_remote_urls")]
    pub allow_remote_urls: bool,
}

fn default_allow_remote_urls() -> bool {
    true
}

impl Default for MediaFetcher {
    fn default() -> Self {
        Self {
            user_agent: DEFAULT_HTTP_USER_AGENT.to_string(),
            allow_direct_ip: false,
            allow_direct_port: false,
            allow_private_ips: false,
            allowed_media_domains: None,
            timeout: Some(DEFAULT_HTTP_TIMEOUT),
            allow_remote_urls: default_allow_remote_urls(),
        }
    }
}

impl MediaFetcher {
    fn with_internal_access(allow_internal: bool) -> Self {
        Self {
            allow_direct_ip: allow_internal,
            allow_direct_port: allow_internal,
            allow_private_ips: allow_internal,
            ..Self::default()
        }
    }

    /// Build a `MediaFetcher` whose defaults respect the shared
    /// `DYN_MM_ALLOW_INTERNAL` environment variable. Mirrors the Python
    /// `UrlValidationPolicy.from_env()` behavior so both fetch paths
    /// (frontend decode in Rust, backend decode in Python) honor the
    /// same on-prem opt-in flag.
    ///
    /// `DYN_MM_ALLOW_INTERNAL=1` flips `allow_direct_ip`,
    /// `allow_direct_port`, and `allow_private_ips` all to `true` at
    /// once.
    ///
    /// `DYN_MM_ALLOW_REMOTE_URLS=0` (or any other false value) sets
    /// `allow_remote_urls` to `false`.
    pub fn from_env() -> Self {
        let allow_internal = std::env::var("DYN_MM_ALLOW_INTERNAL").ok().as_deref() == Some("1");
        let allow_remote = std::env::var("DYN_MM_ALLOW_REMOTE_URLS").ok();
        Self {
            allow_remote_urls: Self::allow_remote_urls_from(allow_remote.as_deref()),
            ..Self::with_internal_access(allow_internal)
        }
    }

    /// Unset or empty keeps remote URLs on. A value that is not a boolean
    /// turns them off, so a typo fails closed.
    fn allow_remote_urls_from(value: Option<&str>) -> bool {
        let Some(value) = value.filter(|v| !v.trim().is_empty()) else {
            return true;
        };
        dynamo_runtime::config::parse_bool(value).unwrap_or_else(|error| {
            tracing::error!(%error, "Invalid DYN_MM_ALLOW_REMOTE_URLS; disabling remote media URLs");
            false
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `video` exists only with media-video, so the update is needed in one build and not the other.
    #[allow(clippy::needless_update)]
    #[test]
    fn exif_orientation_comes_from_the_card() {
        for apply in [false, true] {
            let mut card = MediaDecoder {
                image: Some(ImageDecoder::default()),
                apply_exif_orientation: apply,
                ..Default::default()
            };
            card.image.as_mut().unwrap().apply_exif_orientation = !apply;
            card.configure_image_decoder();
            assert_eq!(card.image.as_ref().unwrap().apply_exif_orientation, apply);
        }
        for (sources, other) in [
            (ExifSources::VllmRs, ExifSources::Pillow),
            (ExifSources::Pillow, ExifSources::VllmRs),
        ] {
            let mut card = MediaDecoder {
                image: Some(ImageDecoder::default()),
                exif_sources: sources,
                ..Default::default()
            };
            card.image.as_mut().unwrap().exif_sources = other;
            card.configure_image_decoder();
            assert_eq!(card.image.as_ref().unwrap().exif_sources, sources);
        }

        let mut card = MediaDecoder::default();
        card.configure_image_decoder();
        assert!(card.image.is_none());
    }

    #[test]
    fn exif_orientation_is_off_unless_the_card_sets_it() {
        let old_card: MediaDecoder =
            serde_json::from_value(serde_json::json!({"image": {}})).unwrap();
        assert!(!old_card.apply_exif_orientation);
        let default = serde_json::to_value(&old_card).unwrap();
        assert!(default.get("apply_exif_orientation").is_none());

        let card = serde_json::to_value(MediaDecoder {
            apply_exif_orientation: true,
            ..old_card
        })
        .unwrap();
        assert_eq!(card["apply_exif_orientation"], true);
        assert!(card["image"].get("apply_exif_orientation").is_none());
        assert!(
            serde_json::from_value::<MediaDecoder>(card)
                .unwrap()
                .apply_exif_orientation
        );
    }

    /// What keeps a frontend and a worker of different versions working as before.
    #[test]
    fn exif_sources_are_vllm_rs_unless_the_card_names_them() {
        // The card of a worker that predates the field: the set that frontend always read.
        let old_card: MediaDecoder = serde_json::from_value(
            serde_json::json!({"image": {}, "apply_exif_orientation": true}),
        )
        .unwrap();
        assert_eq!(old_card.exif_sources, ExifSources::VllmRs);
        // The default is not written, so a worker that names no set writes the card it
        // wrote before.
        let written = serde_json::to_value(&old_card).unwrap();
        assert!(written.get("exif_sources").is_none());

        // A named set is a top-level field, where a frontend that predates it ignores it:
        // `MediaDecoder` takes unknown fields, `image` does not.
        let card = serde_json::to_value(MediaDecoder {
            exif_sources: ExifSources::Pillow,
            ..old_card
        })
        .unwrap();
        assert_eq!(card["exif_sources"], "pillow");
        assert!(card["image"].get("exif_sources").is_none());
        assert_eq!(
            serde_json::from_value::<MediaDecoder>(card)
                .unwrap()
                .exif_sources,
            ExifSources::Pillow
        );
        let later_card = serde_json::json!({"image": {}, "a_field_of_a_later_release": 1});
        assert!(serde_json::from_value::<MediaDecoder>(later_card).is_ok());
        let in_image = serde_json::json!({"image": {"exif_sources": "pillow"}});
        assert!(serde_json::from_value::<MediaDecoder>(in_image).is_err());

        // A set that this frontend does not know is an error, not another set.
        let unknown = serde_json::json!({"image": {}, "exif_sources": "exiftool"});
        assert!(serde_json::from_value::<MediaDecoder>(unknown).is_err());
    }

    /// The Python binding takes and gives the name that a card holds.
    #[test]
    fn exif_sources_have_one_name_in_a_card_and_in_the_binding() {
        for sources in [ExifSources::VllmRs, ExifSources::Pillow] {
            let name = sources.to_string();
            assert_eq!(serde_json::to_value(sources).unwrap(), name.as_str());
            assert_eq!(name.parse::<ExifSources>().unwrap(), sources);
        }
        assert_eq!(ExifSources::VllmRs.to_string(), "vllm_rs");
        assert_eq!(ExifSources::Pillow.to_string(), "pillow");
        assert!("Pillow".parse::<ExifSources>().is_err());
    }

    #[test]
    fn test_allow_remote_urls_from_env_value() {
        for off in [Some("0"), Some("disabled")] {
            assert!(!MediaFetcher::allow_remote_urls_from(off));
        }
        for on in [None, Some("1"), Some("")] {
            assert!(MediaFetcher::allow_remote_urls_from(on));
        }
    }

    #[test]
    fn test_internal_access_defaults() {
        let f = MediaFetcher::with_internal_access(false);
        assert!(!f.allow_private_ips);
        assert!(!f.allow_direct_ip);
        assert!(!f.allow_direct_port);

        let f = MediaFetcher::with_internal_access(true);
        assert!(f.allow_private_ips);
        assert!(f.allow_direct_ip);
        assert!(f.allow_direct_port);
    }
}
