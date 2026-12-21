// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inputs for dedicated Encode pickers. Counts include URL and UUID-only slots.
//! Pixel and frame totals require a valid decoded shape for every item of that
//! modality. No items means a known zero. The host never fetches media for a pick.

use crate::{WorkerInputView, WorkerInputs, WorkerSelectionRequest};

/// Request media summaries on the Rust frontend's dedicated Encode hop.
pub const ENCODER_WORK: WorkerInputs = WorkerInputs::ENCODER_WORK;

/// Media supplied for encoding, before any model-specific resizing, caching or batching.
/// Counts have no weights. A video contributes its sampled frames, not its source FPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderWork {
    pub(crate) images: usize,
    pub(crate) videos: usize,
    pub(crate) audio: usize,
    pub(crate) other: usize,
    pub(crate) image_pixels: Option<u64>,
    pub(crate) video: Option<(u64, u64)>,
}

impl EncoderWork {
    /// Number of image slots.
    pub fn images(self) -> usize {
        self.images
    }

    /// Number of video clips.
    pub fn videos(self) -> usize {
        self.videos
    }

    /// Number of audio clips. The frontend has no reliable duration for a URL.
    pub fn audio_clips(self) -> usize {
        self.audio
    }

    /// Number of slots with an unrecognized modality.
    pub fn other_items(self) -> usize {
        self.other
    }

    /// Sum of decoded image heights times widths, or None for unknown shapes or overflow.
    pub fn image_pixels(self) -> Option<u64> {
        self.image_pixels
    }

    /// Total decoded frames, or None if video shapes or totals are unavailable.
    pub fn video_frames(self) -> Option<u64> {
        self.video.map(|(frames, _)| frames)
    }

    /// Sum of frames times height times width, or None if unavailable.
    pub fn video_pixels(self) -> Option<u64> {
        self.video.map(|(_, pixels)| pixels)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// The request being placed. Available only to a picker declaring [`ENCODER_WORK`].
pub trait EncoderWorkRequest: sealed::Sealed {
    fn encoder_work(&self) -> Option<&EncoderWork>;
}

impl sealed::Sealed for WorkerSelectionRequest<'_> {}
impl EncoderWorkRequest for WorkerSelectionRequest<'_> {
    fn encoder_work(&self) -> Option<&EncoderWork> {
        self.encoder_work
    }
}

/// In-flight media for this frontend and encoder generation, before this pick.
/// Endpoint-wide active request counts can include calls outside this generation.
/// Counts cover the entire encode call until its stream ends or the attempt is dropped.
/// They exclude work from other frontends and do not measure remaining execution time.
pub trait EncoderWorkByRow: sealed::Sealed {
    /// Idle rows have zero counts. Returns None outside the declared input or row range.
    fn active_encoder_work(self, row: usize) -> Option<EncoderWork>;
}

impl sealed::Sealed for WorkerInputView<'_> {}
impl EncoderWorkByRow for WorkerInputView<'_> {
    fn active_encoder_work(self, row: usize) -> Option<EncoderWork> {
        self.encoder_work_for_row(row)
    }
}
