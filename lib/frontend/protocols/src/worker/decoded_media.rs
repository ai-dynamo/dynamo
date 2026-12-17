// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire form of media the frontend decoded and registered for RDMA transfer.
//!
//! [`MultimodalData::Decoded`](super::preprocessor::MultimodalData) carries this descriptor
//! to the worker, which reads the pixels through NIXL. Only the serialized fields are defined
//! here, as plain serde types: the frontend's media loader owns the decoder and NIXL types and
//! converts its own descriptor into this one. Field names, order and serde attributes are the
//! wire contract; the loader's tests compare the two forms byte for byte.

use std::any::Any;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Memory kind of a NIXL-registered region, by NIXL's names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NixlMemType {
    Dram,
    Vram,
    Block,
    Object,
    File,
    Unknown,
}

/// The registered memory region a worker reads the decoded media from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NixlRegionDescriptor {
    /// Base address of the memory region.
    pub addr: u64,
    /// Size of the memory region in bytes.
    pub size: usize,
    /// Type of memory (host, device, etc.).
    pub mem_type: NixlMemType,
    /// Device identifier (GPU index for device memory, 0 for host memory).
    pub device_id: u64,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Serialize, Deserialize)]
pub enum DecodedMediaDataType {
    UINT8,
}

#[allow(clippy::upper_case_acronyms)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub enum DecodedImageLayout {
    HWC,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DecodedImageMetadata {
    /// Container format of the encoded image, by the `image` crate's variant name.
    pub format: Option<String>,
    /// Pixel type of the decoded buffer, by the `image` crate's variant name.
    pub color_type: String,
    pub layout: DecodedImageLayout,
}

/// What the worker's engine would have got from its own video loader next to
/// the frames: the clip as the loader's library reports it, and which of its
/// frames these are.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DecodedVideoMetadata {
    /// Frames per second of the clip.
    pub source_fps: f64,
    /// Seconds the clip lasts.
    pub source_duration: f64,
    /// The time of each frame sent. A frontend that sends `frames_indices`
    /// sets `frames_indices[i] / source_fps`, so that a worker that predates
    /// `frames_indices` and takes `round(timestamp * source_fps)` gets the
    /// same indices.
    // TODO(v1.11): remove when v1.8 workers leave the N-2 window.
    pub sampled_timestamps: Vec<f64>,
    /// The source frame of each frame sent, in display order from 0. Empty
    /// from a frontend that predates the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub frames_indices: Vec<u64>,
    /// How many frames the clip has. `None` from a frontend that predates
    /// the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_num_frames: Option<u64>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub enum DecodedMediaMetadata {
    Image(DecodedImageMetadata),
    Video(DecodedVideoMetadata),
}

/// Tensor metadata of the decoded media.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DecodedMediaTensorInfo {
    pub shape: Vec<usize>,
    pub dtype: DecodedMediaDataType,
    pub metadata: Option<DecodedMediaMetadata>,
}

/// Decoded media data NIXL descriptor (sent to the next step in the pipeline / NATS).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct DecodedMediaDescriptor {
    /// b64 agent metadata
    pub nixl_metadata: String,
    /// tensor descriptor
    pub nixl_descriptor: NixlRegionDescriptor,

    #[serde(flatten)]
    pub tensor_info: DecodedMediaTensorInfo,

    /// Canonical xxh3-64 key for decoded media. Image identity covers shape,
    /// dtype, and RGB bytes; video identity additionally covers decoded
    /// metadata that affects the model-visible token sequence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_hash: Option<String>,

    /// Keeps the registered buffer alive while the descriptor is alive. The frontend's
    /// media loader sets it; it is never serialized, so a descriptor read from the wire
    /// has none.
    #[serde(skip, default)]
    pub source_storage: Option<Arc<dyn Any + Send + Sync>>,
}

impl DecodedMediaDescriptor {
    /// Canonical cache/routing key serialized on the descriptor.
    pub fn content_hash_key(&self) -> Option<&str> {
        self.content_hash.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The video variant is always part of the wire type, so a frontend built without
    /// `media-ffmpeg` still reads and forwards what a video-decoding peer wrote.
    #[test]
    fn video_metadata_round_trips_without_the_decoder_feature() {
        let json = serde_json::json!({
            "nixl_metadata": "b64:eJwrSS0uAQAEXQHB",
            "nixl_descriptor": {"addr": 1, "size": 24, "mem_type": "Dram", "device_id": 0},
            "shape": [2, 1, 2, 3],
            "dtype": "UINT8",
            "metadata": {"Video": {
                "source_fps": 24.0,
                "source_duration": 10.0,
                "sampled_timestamps": [0.0, 5.0],
            }},
            "content_hash": "fedcba9876543210",
        });
        let descriptor: DecodedMediaDescriptor = serde_json::from_value(json.clone()).unwrap();
        assert!(matches!(
            descriptor.tensor_info.metadata,
            Some(DecodedMediaMetadata::Video(_))
        ));
        assert_eq!(serde_json::to_value(&descriptor).unwrap(), json);
    }

    /// The legacy video metadata, as releases up to v1.8 write and read it.
    #[derive(Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct OldVideoMetadata {
        source_fps: f64,
        source_duration: f64,
        sampled_timestamps: Vec<f64>,
    }

    /// `frames_indices` and `total_num_frames` across versions: an old
    /// frontend's metadata reads as "not sent" and is written back as it
    /// came, and a new frontend's metadata still holds every field an old
    /// reader needs (the Python workers read the map by key and ignore the
    /// rest).
    #[test]
    fn video_frame_indices_are_optional_on_the_wire() {
        let old = serde_json::json!({
            "source_fps": 2.0,
            "source_duration": 3.0,
            "sampled_timestamps": [0.0, 1.0, 2.5],
        });
        let read: DecodedVideoMetadata = serde_json::from_value(old.clone()).unwrap();
        assert!(read.frames_indices.is_empty());
        assert_eq!(read.total_num_frames, None);
        assert_eq!(serde_json::to_value(&read).unwrap(), old);

        let new = DecodedVideoMetadata {
            frames_indices: vec![0, 2, 5],
            total_num_frames: Some(6),
            ..read
        };
        let mut written = serde_json::to_value(&new).unwrap();
        assert_eq!(written["frames_indices"], serde_json::json!([0, 2, 5]));
        assert_eq!(written["total_num_frames"], 6);
        // Without the two new keys it is the old shape.
        let map = written.as_object_mut().unwrap();
        map.remove("frames_indices");
        map.remove("total_num_frames");
        serde_json::from_value::<OldVideoMetadata>(written).unwrap();

        // The request plane writes structs as MessagePack maps.
        let packed = rmp_serde::to_vec_named(&new).unwrap();
        let read: DecodedVideoMetadata = rmp_serde::from_slice(&packed).unwrap();
        assert_eq!(read.frames_indices, [0, 2, 5]);
        assert_eq!(read.total_num_frames, Some(6));
        let old_packed = rmp_serde::to_vec_named(&OldVideoMetadata {
            source_fps: 2.0,
            source_duration: 3.0,
            sampled_timestamps: vec![0.0, 1.0, 2.5],
        })
        .unwrap();
        let read: DecodedVideoMetadata = rmp_serde::from_slice(&old_packed).unwrap();
        assert!(read.frames_indices.is_empty());
    }
}
