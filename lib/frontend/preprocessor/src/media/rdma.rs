// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Context;
use anyhow::Result;
use base64::{Engine as _, engine::general_purpose};
use dynamo_memory::SystemStorage;
use dynamo_memory::nixl::{self, AgentConfig, NixlAgent, NixlDescriptor, RegisteredView};
use dynamo_runtime::config::{
    env_config::parse_or_default, environment_names::llm::DYN_MM_NIXL_PROGRESS_DELAY_US,
};
use flate2::{Compression, write::ZlibEncoder};
use ndarray::{ArrayBase, Dimension, OwnedRepr};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::io::Write;
use std::sync::{Arc, LazyLock};

use super::decoders::image::ImageLayout;
use super::decoders::{DecodedMediaMetadata, ImageMetadata};
#[cfg(feature = "media-ffmpeg")]
use dynamo_frontend_protocols::worker::decoded_media::DecodedVideoMetadata;
use dynamo_frontend_protocols::worker::decoded_media::{
    DecodedImageLayout, DecodedImageMetadata, DecodedMediaDataType, DecodedMediaDescriptor,
    DecodedMediaMetadata as WireMediaMetadata, DecodedMediaTensorInfo, NixlMemType,
    NixlRegionDescriptor,
};

#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
pub(crate) enum DataType {
    UINT8,
}

// Common tensor metadata shared between decoded and RDMA descriptors
#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct MediaTensorInfo {
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DataType,
    pub(crate) metadata: Option<DecodedMediaMetadata>,
}

// Decoded media data (image RGB, video frames pixels, ...)
#[derive(Debug)]
pub struct DecodedMediaData {
    pub(crate) data: SystemStorage,
    pub(crate) tensor_info: MediaTensorInfo,
    pub(crate) content_hash: Option<u64>,
}

// Decoded media data NIXL descriptor. The media loader builds and caches this typed form;
// requests carry it as the `DecodedMediaDescriptor` wire struct (see the `TryFrom` below),
// which serializes to the same bytes.

#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct RdmaMediaDataDescriptor {
    // b64 agent metadata
    pub(crate) nixl_metadata: String,
    // tensor descriptor
    pub(crate) nixl_descriptor: NixlDescriptor,

    #[serde(flatten)]
    pub(crate) tensor_info: MediaTensorInfo,

    /// Canonical xxh3-64 key for decoded media. Image identity covers shape,
    /// dtype, and RGB bytes; video identity additionally covers decoded
    /// metadata that affects the model-visible token sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) content_hash: Option<String>,

    // reference to the actual data, kept alive while the rdma descriptor is alive
    #[serde(skip, default)]
    #[allow(dead_code)]
    pub(crate) source_storage: Option<Arc<nixl::NixlRegistered<SystemStorage>>>,
}

impl RdmaMediaDataDescriptor {
    #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
    fn local_payload(&self) -> Option<&[u8]> {
        use dynamo_memory::actions::Slice;
        let registered = self.source_storage.as_ref()?;
        let storage = registered.storage();
        // SAFETY: the descriptor keeps the registered SystemStorage alive and
        // request construction does not mutate it while this borrow exists.
        unsafe { storage.as_slice().ok() }
    }

    /// Canonical cache/routing key serialized on the descriptor.
    #[cfg(feature = "mm-routing")]
    pub(crate) fn content_hash_key(&self) -> Option<&str> {
        self.content_hash.as_deref()
    }

    /// Numeric form used by MM-aware KV routing.
    #[cfg(feature = "mm-routing")]
    pub(crate) fn content_hash(&self) -> Option<u64> {
        self.content_hash_key()
            .and_then(|key| u64::from_str_radix(key, 16).ok())
    }

    /// Canonical identity for one frontend-decoded video:
    /// `(modality, shape, dtype, decoded metadata, sampled RGB bytes)`.
    /// Metadata is serialized from the typed loader metadata, so a new model-visible
    /// field joins the identity. The conversion to the wire form destructures the same
    /// struct, so that field cannot be left off the wire unnoticed.
    #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
    pub(crate) fn video_content_hash(&self) -> Result<u64> {
        self.video_metadata()?;
        self.content_hash()
            .context("decoded video content hash is missing")
    }

    #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
    pub(crate) fn video_metadata(&self) -> Result<&super::decoders::VideoMetadata> {
        match self.tensor_info.metadata.as_ref() {
            Some(DecodedMediaMetadata::Video(metadata)) => Ok(metadata),
            Some(_) => anyhow::bail!("decoded media metadata is not video metadata"),
            None => anyhow::bail!("decoded video metadata is missing"),
        }
    }

    /// Validate the contiguous `[T, H, W, 3]` payload and return its video
    /// dimensions without copying or preprocessing pixels.
    #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
    pub(crate) fn video_dimensions(&self) -> Result<(usize, u32, u32)> {
        let bytes = self
            .local_payload()
            .ok_or_else(|| anyhow::anyhow!("decoded video has no local payload"))?;
        video_dimensions_from_parts(&self.tensor_info, bytes)
    }
}

/// The serde name of a unit enum variant. `image` marks its enums `#[non_exhaustive]`, so the
/// wire descriptor carries them by name instead of mirroring their variants.
fn wire_variant_name<T: Serialize>(value: &T) -> Result<String> {
    match serde_json::to_value(value)? {
        serde_json::Value::String(name) => Ok(name),
        other => anyhow::bail!("expected a unit enum variant, got {other}"),
    }
}

/// The wire form a request carries. Every serialized field is copied as is, and the
/// registered storage moves into the wire struct's type-erased keep-alive handle.
impl TryFrom<RdmaMediaDataDescriptor> for DecodedMediaDescriptor {
    type Error = anyhow::Error;

    fn try_from(descriptor: RdmaMediaDataDescriptor) -> Result<Self> {
        let RdmaMediaDataDescriptor {
            nixl_metadata,
            nixl_descriptor,
            tensor_info,
            content_hash,
            source_storage,
        } = descriptor;
        let MediaTensorInfo {
            shape,
            dtype,
            metadata,
        } = tensor_info;
        let metadata = match metadata {
            Some(DecodedMediaMetadata::Image(ImageMetadata {
                format,
                color_type,
                layout,
            })) => Some(WireMediaMetadata::Image(DecodedImageMetadata {
                format: format.as_ref().map(wire_variant_name).transpose()?,
                color_type: wire_variant_name(&color_type)?,
                layout: match layout {
                    ImageLayout::HWC => DecodedImageLayout::HWC,
                },
            })),
            #[cfg(feature = "media-ffmpeg")]
            Some(DecodedMediaMetadata::Video(super::decoders::VideoMetadata {
                source_fps,
                source_duration,
                sampled_timestamps,
                frames_indices,
                total_num_frames,
            })) => Some(WireMediaMetadata::Video(DecodedVideoMetadata {
                source_fps,
                source_duration,
                sampled_timestamps,
                frames_indices,
                total_num_frames: Some(total_num_frames),
            })),
            None => None,
        };
        Ok(Self {
            nixl_metadata,
            nixl_descriptor: NixlRegionDescriptor {
                addr: nixl_descriptor.addr,
                size: nixl_descriptor.size,
                mem_type: match nixl_descriptor.mem_type {
                    nixl::MemType::Dram => NixlMemType::Dram,
                    nixl::MemType::Vram => NixlMemType::Vram,
                    nixl::MemType::Block => NixlMemType::Block,
                    nixl::MemType::Object => NixlMemType::Object,
                    nixl::MemType::File => NixlMemType::File,
                    nixl::MemType::Unknown => NixlMemType::Unknown,
                },
                device_id: nixl_descriptor.device_id,
            },
            tensor_info: DecodedMediaTensorInfo {
                shape,
                dtype: match dtype {
                    DataType::UINT8 => DecodedMediaDataType::UINT8,
                },
                metadata,
            },
            content_hash,
            source_storage: source_storage.map(|storage| storage as Arc<dyn Any + Send + Sync>),
        })
    }
}

/// The identity of a decoded video: `dynamo-multimodal`'s canonical video
/// hash over the shape, the dtype, the JSON of the video metadata and the
/// frame bytes.
#[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
fn hash_video_content(tensor_info: &MediaTensorInfo, bytes: &[u8]) -> Result<u64> {
    anyhow::ensure!(!bytes.is_empty(), "decoded video payload is empty");
    let metadata = tensor_info
        .metadata
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("decoded video metadata is missing"))?;
    let DecodedMediaMetadata::Video(metadata) = metadata else {
        anyhow::bail!("decoded media metadata is not video metadata");
    };
    let metadata_bytes = serde_json::to_vec(metadata)
        .map_err(|error| anyhow::anyhow!("failed to serialize video metadata: {error}"))?;
    let dtype = match tensor_info.dtype {
        DataType::UINT8 => dynamo_multimodal::MediaDtype::U8,
    };
    Ok(dynamo_multimodal::content_hash_canonical_video(
        &tensor_info.shape,
        dtype,
        &metadata_bytes,
        bytes,
    ))
}

#[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
fn video_dimensions_from_parts(
    tensor_info: &MediaTensorInfo,
    bytes: &[u8],
) -> Result<(usize, u32, u32)> {
    let [frames, height, width, channels] = tensor_info.shape.as_slice() else {
        anyhow::bail!(
            "decoded video shape must be [T, H, W, C], got {:?}",
            tensor_info.shape
        );
    };
    anyhow::ensure!(*frames > 0, "decoded video has no frames");
    anyhow::ensure!(
        *height > 0 && *width > 0,
        "decoded video dimensions are zero"
    );
    anyhow::ensure!(*channels == 3, "decoded video must contain RGB frames");
    anyhow::ensure!(
        tensor_info.dtype == DataType::UINT8,
        "decoded video dtype must be uint8"
    );

    let frame_len = height
        .checked_mul(*width)
        .and_then(|value| value.checked_mul(*channels))
        .ok_or_else(|| anyhow::anyhow!("decoded video frame size overflow"))?;
    let expected_len = frames
        .checked_mul(frame_len)
        .ok_or_else(|| anyhow::anyhow!("decoded video payload size overflow"))?;
    anyhow::ensure!(
        bytes.len() == expected_len,
        "decoded video payload has {} bytes, expected {}",
        bytes.len(),
        expected_len
    );
    let width = u32::try_from(*width).context("decoded video width exceeds u32")?;
    let height = u32::try_from(*height).context("decoded video height exceeds u32")?;

    Ok((*frames, width, height))
}

/// The identity of a decoded image: XXH3-64 over the tensor rank, dimensions,
/// dtype and bytes, as `dynamo-multimodal` defines it for routers and engines.
fn canonical_content_hash(shape: &[usize], dtype: DataType, bytes: &[u8]) -> u64 {
    let dtype = match dtype {
        DataType::UINT8 => dynamo_multimodal::MediaDtype::U8,
    };
    dynamo_multimodal::content_hash_canonical_image(shape, dtype, bytes)
}

fn content_hash_for_storage(
    tensor_info: &MediaTensorInfo,
    storage: &SystemStorage,
    _hash_video: bool,
) -> Option<u64> {
    use dynamo_memory::{MemoryDescriptor, actions::Slice};

    if storage.size() == 0 {
        return None;
    }

    // SAFETY: storage owns this stable buffer and is only read while the
    // descriptor is being built, before NIXL can access it concurrently.
    let bytes = unsafe { storage.as_slice().ok()? };
    match tensor_info.metadata.as_ref() {
        Some(DecodedMediaMetadata::Image(_)) => Some(canonical_content_hash(
            &tensor_info.shape,
            tensor_info.dtype,
            bytes,
        )),
        #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
        Some(DecodedMediaMetadata::Video(_)) if _hash_video => {
            match hash_video_content(tensor_info, bytes) {
                Ok(hash) => Some(hash),
                Err(error) => {
                    tracing::debug!(%error, "Skipping exact routing hash for decoded video");
                    None
                }
            }
        }
        #[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
        Some(DecodedMediaMetadata::Video(_)) => None,
        #[cfg(all(not(feature = "mm-routing"), feature = "media-ffmpeg"))]
        Some(DecodedMediaMetadata::Video(_)) => None,
        None => None,
    }
}

impl DecodedMediaData {
    /// Precompute the canonical media hash while still running on the decode
    /// thread. Images are always hashed; videos are hashed only when the
    /// request is eligible for exact MM routing.
    pub(crate) fn compute_content_hash(&mut self, hash_video: bool) {
        self.content_hash = content_hash_for_storage(&self.tensor_info, &self.data, hash_video);
    }

    pub(crate) fn into_rdma_descriptor(
        self,
        nixl_agent: &NixlAgent,
    ) -> Result<RdmaMediaDataDescriptor> {
        let source_storage = self.data;
        let content_hash = self.content_hash.map(|hash| format!("{hash:016x}"));
        let registered = nixl::register_with_nixl(source_storage, nixl_agent, None)
            .map_err(|_| anyhow::anyhow!("Failed to register storage with NIXL"))?;

        let nixl_descriptor = registered.descriptor();
        let nixl_metadata = get_nixl_metadata(nixl_agent, registered.storage())?;

        Ok(RdmaMediaDataDescriptor {
            nixl_metadata,
            nixl_descriptor,
            tensor_info: self.tensor_info,
            content_hash,
            // Keep registered storage alive
            source_storage: Some(Arc::new(registered)),
        })
    }
}

// convert Array{N}<u8> to DecodedMediaData
// TODO: Array1<f32> for audio

impl<D: Dimension> TryFrom<ArrayBase<OwnedRepr<u8>, D>> for DecodedMediaData {
    type Error = anyhow::Error;

    fn try_from(array: ArrayBase<OwnedRepr<u8>, D>) -> Result<Self, Self::Error> {
        let shape = array.shape().to_vec();

        let (data_vec, _) = array.into_raw_vec_and_offset();
        let mut storage = SystemStorage::new(data_vec.len())?;
        unsafe {
            std::ptr::copy_nonoverlapping(data_vec.as_ptr(), storage.as_mut_ptr(), data_vec.len());
        }

        Ok(Self {
            data: storage,
            tensor_info: MediaTensorInfo {
                shape,
                dtype: DataType::UINT8,
                metadata: None,
            },
            content_hash: None,
        })
    }
}

// Get NIXL metadata for a descriptor
// Returns zlib-compressed, base64-encoded metadata in format: "b64:<compressed_base64>"
// This format matches what Python nixl_connect expects for RdmaMetadata.nixl_metadata
// TODO: pre-allocate a fixed NIXL-registered RAM pool so metadata can be cached on the target?
pub(super) fn get_nixl_metadata(agent: &NixlAgent, _storage: &SystemStorage) -> Result<String> {
    // WAR: Until https://github.com/ai-dynamo/nixl/pull/970 is merged, can't use get_local_partial_md
    let nixl_md = agent.raw_agent().get_local_md()?;
    // let mut reg_desc_list = RegDescList::new(MemType::Dram)?;
    // reg_desc_list.add_storage_desc(storage)?;
    // let nixl_partial_md = agent.raw_agent().get_local_partial_md(&reg_desc_list, None)?;

    // Compress with zlib (level 6, matching Python's default)
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(6));
    encoder.write_all(&nixl_md)?;
    let compressed = encoder.finish()?;

    let b64_encoded = general_purpose::STANDARD.encode(&compressed);
    Ok(format!("b64:{}", b64_encoded))
}

// Readers send a notification with each read, and the agent keeps every notification until
// someone takes it. The frontend frees buffers by reference count and never reads them, so
// without this drain each read leaks about 100 bytes.
pub(super) fn drain_nixl_notifications(agent: &NixlAgent) {
    let result = nixl::NotificationMap::new()
        .and_then(|mut notifs| agent.get_notifications(&mut notifs, None));
    if let Err(error) = result {
        tracing::warn!(%error, "failed to drain media-loader NIXL notifications");
    }
}

// NIXL's default progress-thread delay of 0 is the `poll()` timeout of the UCX progress
// thread, so each idle agent spins a core. With a delay, the thread sleeps in `poll()` for
// at most this long and wakes early on UCX events. Keep it short: with UCX over TCP, some
// events do not wake `poll()` and wait for the timeout.
const DEFAULT_PROGRESS_THREAD_DELAY_US: u64 = 1_000;
// NIXL 1.4.1 and earlier cast the delay to `int` before they clamp it. The cast wraps
// modulo 2^32, so values of 2^31 or more give a negative, zero, or unrelated positive
// `poll()` timeout. NIXL main clamps first. 1 s is far below that limit.
const MAX_PROGRESS_THREAD_DELAY_US: u64 = 1_000_000;

static PROGRESS_THREAD_DELAY_US: LazyLock<u64> = LazyLock::new(|| {
    progress_thread_delay_or_default(parse_or_default(
        DYN_MM_NIXL_PROGRESS_DELAY_US,
        DEFAULT_PROGRESS_THREAD_DELAY_US,
    ))
});

fn progress_thread_delay_or_default(delay_us: u64) -> u64 {
    if delay_us <= MAX_PROGRESS_THREAD_DELAY_US {
        return delay_us;
    }
    tracing::warn!(
        env_var = DYN_MM_NIXL_PROGRESS_DELAY_US,
        value = delay_us,
        max = MAX_PROGRESS_THREAD_DELAY_US,
        "invalid environment variable, using default"
    );
    DEFAULT_PROGRESS_THREAD_DELAY_US
}

pub(super) fn get_nixl_agent() -> Result<NixlAgent> {
    let name = format!("media-loader-{}", uuid::Uuid::new_v4());
    let config = AgentConfig {
        pthr_delay_us: *PROGRESS_THREAD_DELAY_US,
        ..AgentConfig::default()
    };
    let mut nixl_agent = NixlAgent::new_with_config(&name, &config)?;
    nixl_agent
        .add_backend("UCX")
        .context("add UCX backend to media-loader NIXL agent")?;
    Ok(nixl_agent)
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_PROGRESS_THREAD_DELAY_US, DataType, MAX_PROGRESS_THREAD_DELAY_US,
        canonical_content_hash, progress_thread_delay_or_default,
    };

    #[test]
    fn progress_thread_delay_out_of_range_uses_default() {
        assert_eq!(progress_thread_delay_or_default(0), 0);
        assert_eq!(
            progress_thread_delay_or_default(MAX_PROGRESS_THREAD_DELAY_US),
            MAX_PROGRESS_THREAD_DELAY_US
        );
        assert_eq!(
            progress_thread_delay_or_default(MAX_PROGRESS_THREAD_DELAY_US + 1),
            DEFAULT_PROGRESS_THREAD_DELAY_US
        );
    }

    /// The wire struct must serialize to the same bytes as the loader's descriptor and read
    /// what it wrote.
    #[test]
    fn wire_descriptor_serializes_like_the_loader_descriptor() {
        use super::super::decoders::image::ImageLayout;
        use super::super::decoders::{DecodedMediaMetadata, ImageMetadata};
        use super::{MediaTensorInfo, RdmaMediaDataDescriptor};
        use dynamo_frontend_protocols::worker::decoded_media::DecodedMediaDescriptor;
        use dynamo_memory::nixl::{MemType, NixlDescriptor};
        use image::{ColorType, ImageFormat};

        let descriptor = |mem_type, metadata, content_hash: Option<&str>| RdmaMediaDataDescriptor {
            nixl_metadata: "b64:eJwrSS0uAQAEXQHB".to_string(),
            nixl_descriptor: NixlDescriptor {
                addr: 0x7f00_dead_beef,
                size: 1125 * 1999 * 4,
                mem_type,
                device_id: 3,
            },
            tensor_info: MediaTensorInfo {
                shape: vec![1125, 1999, 4],
                dtype: DataType::UINT8,
                metadata,
            },
            content_hash: content_hash.map(str::to_string),
            source_storage: None,
        };
        let image = |format, color_type| {
            Some(DecodedMediaMetadata::Image(ImageMetadata {
                format,
                color_type,
                layout: ImageLayout::HWC,
            }))
        };

        let mut cases = vec![
            descriptor(MemType::Dram, None, None),
            descriptor(MemType::Dram, None, Some("7a9bbcb11a898630")),
            descriptor(MemType::Dram, image(None, ColorType::Rgb8), None),
        ];
        for mem_type in [
            MemType::Dram,
            MemType::Vram,
            MemType::Block,
            MemType::Object,
            MemType::File,
            MemType::Unknown,
        ] {
            cases.push(descriptor(
                mem_type,
                image(Some(ImageFormat::Png), ColorType::Rgba8),
                Some("0123456789abcdef"),
            ));
        }
        for format in ImageFormat::all() {
            cases.push(descriptor(
                MemType::Dram,
                image(Some(format), ColorType::Rgb8),
                Some("0123456789abcdef"),
            ));
        }
        for color_type in [
            ColorType::L8,
            ColorType::La8,
            ColorType::Rgb8,
            ColorType::Rgba8,
            ColorType::L16,
            ColorType::La16,
            ColorType::Rgb16,
            ColorType::Rgba16,
            ColorType::Rgb32F,
            ColorType::Rgba32F,
        ] {
            cases.push(descriptor(
                MemType::Dram,
                image(Some(ImageFormat::Jpeg), color_type),
                None,
            ));
        }
        #[cfg(feature = "media-ffmpeg")]
        cases.push(descriptor(
            MemType::Dram,
            Some(DecodedMediaMetadata::Video(
                super::super::decoders::VideoMetadata {
                    source_fps: 23.976,
                    source_duration: 10.5,
                    sampled_timestamps: vec![0.0, 0.1, 5.25],
                    frames_indices: vec![0, 2, 126],
                    total_num_frames: 252,
                },
            )),
            Some("fedcba9876543210"),
        ));

        for old in cases {
            let new = DecodedMediaDescriptor::try_from(old.clone()).unwrap();

            let json = serde_json::to_vec(&old).unwrap();
            assert_eq!(serde_json::to_vec(&new).unwrap(), json);
            let read: DecodedMediaDescriptor = serde_json::from_slice(&json).unwrap();
            assert_eq!(serde_json::to_vec(&read).unwrap(), json);
            let back: RdmaMediaDataDescriptor = serde_json::from_slice(&json).unwrap();
            assert_eq!(serde_json::to_vec(&back).unwrap(), json);

            let packed = rmp_serde::to_vec(&old).unwrap();
            assert_eq!(rmp_serde::to_vec(&new).unwrap(), packed);
            let read: DecodedMediaDescriptor = rmp_serde::from_slice(&packed).unwrap();
            assert_eq!(rmp_serde::to_vec(&read).unwrap(), packed);

            let named = rmp_serde::to_vec_named(&old).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&new).unwrap(), named);
            let read: DecodedMediaDescriptor = rmp_serde::from_slice(&named).unwrap();
            assert_eq!(rmp_serde::to_vec_named(&read).unwrap(), named);
        }
    }

    #[test]
    fn canonical_content_hash_payload_is_stable() {
        let bytes = [0_u8, 1, 2, 3, 4, 5];
        let hash = canonical_content_hash(&[1, 2, 3], DataType::UINT8, &bytes);

        assert_eq!(hash, 0x7a9b_bcb1_1a89_8630);
        assert_eq!(format!("{hash:016x}"), "7a9bbcb11a898630");
    }

    /// The hash is a cross-process key, so it must stay the byte stream that
    /// this crate hashed before it took the `dynamo-multimodal` function.
    #[test]
    fn canonical_content_hash_matches_the_xxh3_byte_stream() {
        let bytes: Vec<u8> = (0..=255).cycle().take(4 * 6 * 3).collect();
        for shape in [
            &[4, 6, 3][..],
            &[6, 4, 3],
            &[1, 24, 3],
            &[72],
            &[2, 2, 6, 3],
            &[0, 0, 3],
        ] {
            let mut hasher = xxhash_rust::xxh3::Xxh3::new();
            hasher.update(&(shape.len() as u64).to_le_bytes());
            for &dim in shape {
                hasher.update(&(dim as u64).to_le_bytes());
            }
            hasher.update(&[0]);
            hasher.update(&bytes);
            assert_eq!(
                canonical_content_hash(shape, DataType::UINT8, &bytes),
                hasher.digest(),
                "{shape:?}"
            );
        }
    }
}
#[cfg(all(test, feature = "mm-routing", feature = "media-ffmpeg"))]
mod video_tests {
    use super::*;
    use crate::media::decoders::VideoMetadata;

    /// The metadata of a 10 s clip at 24 fps of which the frames at
    /// `sampled_timestamps` were kept.
    fn video_info(sampled_timestamps: Vec<f64>) -> MediaTensorInfo {
        let frames_indices = sampled_timestamps
            .iter()
            .map(|timestamp| (timestamp * 24.0).round() as u64)
            .collect();
        MediaTensorInfo {
            shape: vec![2, 1, 2, 3],
            dtype: DataType::UINT8,
            metadata: Some(DecodedMediaMetadata::Video(VideoMetadata {
                source_fps: 24.0,
                source_duration: 10.0,
                sampled_timestamps,
                frames_indices,
                total_num_frames: 240,
            })),
        }
    }

    #[test]
    fn video_hash_covers_metadata_shape_and_rgb_bytes() {
        let bytes = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let info = video_info(vec![0.0, 5.0]);
        let expected = hash_video_content(&info, &bytes).unwrap();

        assert_eq!(hash_video_content(&info, &bytes).unwrap(), expected);

        let changed_metadata = video_info(vec![0.0, 5.1]);
        assert_ne!(
            hash_video_content(&changed_metadata, &bytes).unwrap(),
            expected
        );

        let mut changed_shape = info.clone();
        changed_shape.shape = vec![1, 2, 2, 3];
        assert_ne!(
            hash_video_content(&changed_shape, &bytes).unwrap(),
            expected
        );

        let mut changed_bytes = bytes;
        changed_bytes[0] = 42;
        assert_ne!(hash_video_content(&info, &changed_bytes).unwrap(), expected);
    }

    /// The hash is a cross-process key: a router and a worker must agree on
    /// it. The value was computed outside both crates, with python-xxhash
    /// 4.1.0 (xxHash 0.8.4) over the byte stream of
    /// `video_hash_matches_the_xxh3_byte_stream` with the metadata JSON
    /// below. The same computation gives `0x7e4b54c46acd410c` for the
    /// metadata without `frames_indices` and `total_num_frames`, the value
    /// that `dynamo-multimodal` pins for its hash function.
    #[test]
    fn video_hash_value_is_stable() {
        let bytes = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let info = video_info(vec![0.0, 5.0]);
        let Some(DecodedMediaMetadata::Video(metadata)) = info.metadata.as_ref() else {
            panic!("missing video metadata");
        };
        assert_eq!(
            serde_json::to_string(metadata).unwrap(),
            r#"{"source_fps":24.0,"source_duration":10.0,"sampled_timestamps":[0.0,5.0],"frames_indices":[0,120],"total_num_frames":240}"#
        );

        let hash = hash_video_content(&info, &bytes).unwrap();

        assert_eq!(hash, 0x83bb_a61e_e7eb_86a9);
        assert_eq!(format!("{hash:016x}"), "83bba61ee7eb86a9");
    }

    /// The hash must stay the byte stream that this crate hashed before it
    /// took the `dynamo-multimodal` function: the tag, the shape, the dtype,
    /// the metadata JSON and the frames, with the tag, the metadata and the
    /// frames each after their length.
    #[test]
    fn video_hash_matches_the_xxh3_byte_stream() {
        fn update_len_prefixed(hasher: &mut xxhash_rust::xxh3::Xxh3, bytes: &[u8]) {
            hasher.update(&(bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }

        let bytes: Vec<u8> = (0..=255).cycle().take(4 * 6 * 3 * 2).collect();
        let cases = [
            (vec![2, 4, 6, 3], vec![0.0, 5.0]),
            (vec![2, 6, 4, 3], vec![0.0, 5.0]),
            (vec![4, 2, 6, 3], vec![0.0, 0.1, 5.25, 9.5]),
            (vec![1, 8, 6, 3], vec![0.30000001192092896]),
            (vec![144], vec![]),
        ];
        for (shape, sampled_timestamps) in cases {
            let mut info = video_info(sampled_timestamps);
            info.shape = shape;
            let Some(DecodedMediaMetadata::Video(metadata)) = info.metadata.as_ref() else {
                panic!("missing video metadata");
            };
            let metadata_bytes = serde_json::to_vec(metadata).unwrap();

            let mut hasher = xxhash_rust::xxh3::Xxh3::new();
            update_len_prefixed(&mut hasher, b"video");
            hasher.update(&(info.shape.len() as u64).to_le_bytes());
            for &dim in &info.shape {
                hasher.update(&(dim as u64).to_le_bytes());
            }
            hasher.update(&[0]);
            update_len_prefixed(&mut hasher, &metadata_bytes);
            update_len_prefixed(&mut hasher, &bytes);

            assert_eq!(
                hash_video_content(&info, &bytes).unwrap(),
                hasher.digest(),
                "{:?}",
                info.shape
            );
        }
    }

    #[test]
    fn video_hash_is_precomputed_from_decoded_storage() {
        let bytes = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let info = video_info(vec![0.0, 5.0]);
        let mut storage = SystemStorage::new(bytes.len()).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), storage.as_mut_ptr(), bytes.len());
        }

        assert_eq!(
            content_hash_for_storage(&info, &storage, true),
            Some(hash_video_content(&info, &bytes).unwrap())
        );
    }

    #[test]
    fn video_hash_is_skipped_when_exact_routing_is_ineligible() {
        let bytes = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let info = video_info(vec![0.0, 5.0]);
        let mut storage = SystemStorage::new(bytes.len()).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), storage.as_mut_ptr(), bytes.len());
        }

        assert_eq!(content_hash_for_storage(&info, &storage, false), None);
    }

    #[test]
    fn video_dimensions_validate_rgb_payload_layout() {
        let bytes = [0_u8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let info = video_info(vec![0.0, 5.0]);
        let dimensions = video_dimensions_from_parts(&info, &bytes).unwrap();

        assert_eq!(dimensions, (2, 2, 1));

        let mut rgba = info.clone();
        rgba.shape[3] = 4;
        assert!(video_dimensions_from_parts(&rgba, &bytes).is_err());
        assert!(video_dimensions_from_parts(&info, &bytes[..11]).is_err());
    }
}
