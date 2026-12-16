// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Once, OnceLock};

use anyhow::Result;
use dynamo_multimodal::MmError;
use dynamo_multimodal::video_decode::{
    RgbConversion, Video, VideoBackend, VideoCodec, VideoCodecs, VideoDecodeLimits,
};
use dynamo_runtime::error::{DynamoError, ErrorType};
use ndarray::Array4;
use serde::{Deserialize, Serialize};

use super::Decoder;
use crate::media::{DecodedMediaData, EncodedMediaData, decoders::DecodedMediaMetadata};
use dynamo_model_card::media_config::VideoDecoder;

/// Small time buffer (seconds) to avoid edge cases when seeking near frame boundaries
const FRAME_TIME_BUFFER_SECS: f64 = 0.001;

/// The codecs the frontend decodes: the royalty-free ones, on the CPU. H.264
/// and H.265 are refused; the backends decode them in hardware.
const ACCEPTED_CODECS: VideoCodecs = VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9]);

/// How decoded YUV becomes RGB: as swscale converted it in the FFmpeg decoder
/// this replaced (`RgbConversion::Swscale`: the bytes of FFmpeg 6.1 on
/// x86-64, by the bitstream's BT.601 or BT.709 tag). The crate does not
/// reproduce swscale for frames of odd height and refuses them, so those
/// take its default conversion, which differs from swscale by up to 3 levels
/// per channel.
fn rgb_conversion(height: u32) -> RgbConversion {
    if height.is_multiple_of(2) {
        RgbConversion::Swscale
    } else {
        RgbConversion::Float
    }
}

/// The names `dynamo_multimodal::video_decode` loads libvpx by.
const LIBVPX_NAMES: [&str; 4] = ["libvpx.so.9", "libvpx.so.8", "libvpx.so.7", "libvpx.so"];

#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct VideoMetadata {
    pub(crate) source_fps: f64,
    pub(crate) source_duration: f64,
    pub(crate) sampled_timestamps: Vec<f64>,
}

/// A time in microseconds, as `video-rs` held the sampling targets
/// (`Time::from_secs` and `Time::as_secs` over FFmpeg's `AV_TIME_BASE`).
/// Kept so the targets, and with them the frames picked, stay those of the
/// FFmpeg decoder this replaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Time(i64);

impl Time {
    const UNITS_PER_SEC: f32 = 1_000_000.0;

    fn from_secs(secs: f32) -> Self {
        Self((secs * Self::UNITS_PER_SEC).round() as i64)
    }

    fn as_secs(&self) -> f32 {
        self.0 as f32 * (1.0 / Self::UNITS_PER_SEC)
    }
}

/// Seconds rounded to `f32`, as the FFmpeg decoder reported every time and
/// the frame rate. It rounded the container's integer ticks; this rounds the
/// crate's `f64` seconds, so the last bit of the `f32` can differ.
fn f32_secs(secs: f64) -> f64 {
    f64::from(secs as f32)
}

/// A frame's time from the first frame of the video, given the player times
/// of both. Each is rounded to `f32` before the subtraction, as before.
fn sample_timestamp(time: f64, start_time: f64) -> f64 {
    f32_secs(time) - f32_secs(start_time)
}

fn get_num_requested_frames(
    config: &VideoDecoder,
    duration_secs: f64,
    frame_rate: f64,
    mut total_frames: u64,
) -> Result<u64> {
    if total_frames == 0 && duration_secs > 0.0 && frame_rate > 0.0 {
        total_frames = (duration_secs * frame_rate) as u64;
    }

    anyhow::ensure!(total_frames > 0, "Cannot determine the video frame count");

    let requested_frames = if let Some(target_fps) = config.fps {
        // fps based sampling
        anyhow::ensure!(duration_secs > 0.0, "Cannot determine the video duration");
        (duration_secs * target_fps) as u64
    } else {
        // frame count based sampling; the last fallback is to decode all frames
        config.num_frames.unwrap_or(total_frames)
    };

    let requested_frames = requested_frames
        .min(config.max_frames.unwrap_or(requested_frames))
        .max(1);

    anyhow::ensure!(
        requested_frames > 0 && requested_frames <= total_frames,
        "Cannot decode {requested_frames} frames from {total_frames} total frames",
    );

    Ok(requested_frames)
}

fn check_max_alloc(width: u32, height: u32, requested_frames: u64, max_alloc: u64) -> Result<()> {
    let requested_alloc = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|size| size.checked_mul(requested_frames))
        .and_then(|size| size.checked_mul(3))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Video dimensions {requested_frames}x{width}x{height}x3 exceed max alloc {max_alloc}"
            )
        })?;
    anyhow::ensure!(
        requested_alloc <= max_alloc,
        "Video dimensions {requested_frames}x{width}x{height}x3 exceed max alloc {max_alloc}"
    );
    Ok(())
}

fn get_target_times(
    requested_frames: u64,
    duration_secs: f64,
    frame_rate: f64,
) -> Result<Vec<Time>> {
    anyhow::ensure!(
        requested_frames > 0,
        "Invalid requested frames {requested_frames}"
    );
    anyhow::ensure!(duration_secs > 0.0, "Invalid duration {duration_secs}");
    anyhow::ensure!(frame_rate > 0.0, "Invalid frame rate {frame_rate}");

    let frame_duration = 1.0 / frame_rate;
    // Add small buffer to avoid edge cases
    // Variable frame rate might not work well here
    let last_frame_time = (duration_secs - frame_duration - FRAME_TIME_BUFFER_SECS).max(0.0);

    if requested_frames == 1 {
        return Ok(vec![Time::from_secs(last_frame_time as f32 / 2.0)]);
    }

    Ok((0..requested_frames)
        .map(|i| {
            let time_secs = (i as f64 * last_frame_time) / (requested_frames as f64 - 1.0);
            Time::from_secs(time_secs.max(0.0) as f32)
        })
        .collect())
}

/// The frames to decode, as indices into `frame_times` (the player time of
/// every frame, in display order): for each target time in turn, the first
/// frame at or after it. A frame serves one target only, so fewer frames than
/// targets come back when the targets run past the last frame.
fn select_frames(frame_times: &[f64], start_time: f64, target_times: &[Time]) -> Vec<u64> {
    let mut indices = Vec::with_capacity(target_times.len());
    for (index, &time) in frame_times.iter().enumerate() {
        let Some(target) = target_times.get(indices.len()) else {
            break;
        };
        if sample_timestamp(time, start_time) >= target.as_secs() as f64 {
            indices.push(index as u64);
        }
    }
    indices
}

/// What the frontend lets the crate decode: VP8 and VP9, on the CPU, with at
/// most `max_alloc` bytes of RGB output. The crate's other limits keep their
/// defaults (8192 x 8192 frames, a 512 MiB WebM / Matroska file).
fn decode_limits(max_alloc: u64) -> VideoDecodeLimits {
    let mut limits = VideoDecodeLimits::default();
    limits.codecs = ACCEPTED_CODECS;
    limits.backend = VideoBackend::Cpu;
    limits.max_output_bytes = usize::try_from(max_alloc).unwrap_or(usize::MAX);
    limits
}

/// Whether libvpx can be loaded. The crate loads it at run time and reports
/// its absence as an unsupported video, which is the host's fault, not the
/// client's; this tells the two apart. Checked once per process.
fn libvpx_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        LIBVPX_NAMES.iter().any(|name| {
            // SAFETY: libvpx runs no code that depends on this process when
            // it is loaded, and the crate loads the same library to decode.
            unsafe { libloading::Library::new(name) }.is_ok()
        })
    })
}

/// Warn once, when a model that takes video is loaded, if no video can be
/// decoded on this host.
pub(crate) fn warn_if_libvpx_unavailable() {
    static WARNING: Once = Once::new();
    if !libvpx_available() {
        WARNING.call_once(|| {
            tracing::warn!(
                "frontend video decoding is enabled, but libvpx could not be loaded \
                 (tried {LIBVPX_NAMES:?}); video requests will fail"
            );
        });
    }
}

/// A failure that is the host's and not the client's video: it stays a 500.
fn host_fault(message: String) -> anyhow::Error {
    DynamoError::builder()
        .error_type(ErrorType::Internal)
        .message(message)
        .build()
        .into()
}

/// The error for a video that could not be opened. The crate's `Internal` is
/// a host fault. Anything else is the client's video, which the media loader
/// turns into a 400 with its fixed public message.
fn video_open_error(error: MmError) -> anyhow::Error {
    if matches!(error, MmError::Internal { .. }) {
        return host_fault(format!("failed to open the video for decoding: {error}"));
    }
    anyhow::anyhow!(
        "failed to open the video for decoding: {error}. If the input uses a \
         codec other than VP8/VP9 (e.g. H.264 or H.265), note this \
         frontend decoder decodes only VP8/VP9 -- \
         re-encode to VP9, e.g. `ffmpeg -i input.mp4 -c:v libvpx-vp9 -an \
         output.webm`, or send it to the backend, where H.264/H.265 \
         decode in hardware via NVDEC. Otherwise the input may be \
         malformed or not a video."
    )
}

/// The error for a video that opened and did not decode; see
/// [`video_open_error`]. A missing libvpx is also a host fault.
fn video_decode_error(error: MmError, libvpx_available: bool) -> anyhow::Error {
    match error {
        MmError::Internal { .. } => host_fault(format!("failed to decode the video: {error}")),
        MmError::Unsupported { .. } if !libvpx_available => host_fault(format!(
            "failed to decode the video: libvpx could not be loaded \
             (tried {LIBVPX_NAMES:?}): {error}"
        )),
        error => anyhow::Error::new(error).context("failed to decode the video"),
    }
}

fn decode_video(config: &VideoDecoder, bytes: Vec<u8>) -> Result<DecodedMediaData> {
    let max_alloc = config.limits.max_alloc.unwrap_or(u64::MAX);
    let limits = decode_limits(max_alloc);
    // Not strict: also open an MP4 whose media data is cut short, and decode
    // the frames that are there.
    let video = if config.strict {
        Video::open(&bytes, &limits)
    } else {
        Video::open_lenient(&bytes, &limits)
    }
    .map_err(video_open_error)?;
    let info = video.info();

    // The rate the container declares, else frames over duration.
    let source_fps = f32_secs(info.declared_fps.unwrap_or(info.fps));
    anyhow::ensure!(
        source_fps.is_finite(),
        "Cannot determine the video frame rate"
    );
    // The video track's own duration: an audio track that outlasts the video
    // does not stretch the sampling.
    let source_duration = f32_secs(info.video_duration);

    // Duration and frame count come from file metadata and might be inaccurate.
    let requested_frames =
        get_num_requested_frames(config, source_duration, source_fps, info.frame_count)?;
    let (width, height) = (info.width, info.height);
    anyhow::ensure!(
        width > 0 && height > 0,
        "Invalid video dimensions {width}x{height}"
    );
    check_max_alloc(width, height, requested_frames, max_alloc)?;
    let target_times = get_target_times(requested_frames, source_duration, source_fps)?;

    // Times are counted from the first frame of the video, not from the
    // start of the container's timeline.
    let frame_times = video.frame_times();
    let indices = select_frames(&frame_times, info.start_time, &target_times);
    anyhow::ensure!(
        !config.strict || indices.len() == target_times.len(),
        "Reached the end of the video after selecting {} of {requested_frames} requested frames",
        indices.len()
    );
    anyhow::ensure!(
        !indices.is_empty(),
        "Failed to decode any frames, check for video corruption"
    );

    let conversion = rgb_conversion(height);
    let (frames, indices) = if config.strict {
        let frames = video
            .decode_with(&indices, None, &limits, conversion)
            .map_err(|error| video_decode_error(error, libvpx_available()))?;
        (frames, indices)
    } else {
        // Keeps the frames that decoded. A frame that fails takes the
        // requested frames after it with it, up to the next key frame.
        let kept = video
            .decode_lenient(&indices, None, &limits, conversion)
            .map_err(|error| video_decode_error(error, libvpx_available()))?;
        if let Some(error) = &kept.first_failure {
            tracing::debug!(
                %error,
                dropped = kept.dropped,
                "Skipping video frames that failed to decode"
            );
        }
        (kept.frames, kept.indices)
    };

    let num_frames_decoded = frames.frame_count();
    anyhow::ensure!(
        num_frames_decoded > 0,
        "Failed to decode any frames, check for video corruption"
    );
    anyhow::ensure!(
        num_frames_decoded == indices.len(),
        "The decoder returned {num_frames_decoded} frames for {} frame indices",
        indices.len()
    );
    let sampled_timestamps = indices
        .iter()
        .map(|&index| sample_timestamp(frame_times[index as usize], info.start_time))
        .collect();

    let shape = (num_frames_decoded, frames.height(), frames.width(), 3);
    let array = Array4::from_shape_vec(shape, frames.into_rgb())?;
    let mut decoded: DecodedMediaData = array.try_into()?;
    decoded.tensor_info.metadata = Some(DecodedMediaMetadata::Video(VideoMetadata {
        source_fps,
        source_duration,
        sampled_timestamps,
    }));
    Ok(decoded)
}

impl Decoder for VideoDecoder {
    fn with_runtime(&self, runtime: Option<&Self>) -> Self {
        match runtime {
            Some(r) => {
                let mut d = r.clone();
                d.limits.clone_from(&self.limits);
                d
            }
            None => self.clone(),
        }
    }

    fn decode(&self, data: EncodedMediaData) -> Result<DecodedMediaData> {
        anyhow::ensure!(
            self.fps.is_none() || self.num_frames.is_none(),
            "fps and num_frames cannot be specified at the same time"
        );

        anyhow::ensure!(
            self.max_frames.is_none() || self.num_frames.is_none(),
            "max_frames and num_frames cannot be specified at the same time"
        );

        decode_video(self, data.into_bytes()?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::rdma::DataType;
    use super::*;
    use dynamo_model_card::media_config::VideoDecoderLimits;
    use rstest::rstest;

    fn media_path(filename: &str) -> String {
        format!(
            "{}/../llm/tests/data/media/{}",
            env!("CARGO_MANIFEST_DIR"),
            filename
        )
    }

    fn read_media(filename: &str) -> Vec<u8> {
        let path = media_path(filename);
        std::fs::read(&path).unwrap_or_else(|_| panic!("Failed to read test video: {}", path))
    }

    /// Load test video and parse expected dimensions from filename.
    /// Filename format: "{resolution}_{frames}.mp4" (e.g., "240p_10.mp4" -> 320x240, 10 frames)
    /// Fixtures are VP9-in-mp4: the frontend only decodes a narrow
    /// allowlist (VP8/VP9), so H.264 fixtures would not decode. Regenerate with
    /// `ffmpeg -f lavfi -i testsrc2=size=WxH:rate=1 -frames:v N -c:v libvpx-vp9 -g 1 -strict -2 {resolution}_{frames}.mp4`.
    fn load_test_video(filename: &str) -> (EncodedMediaData, u32, u32, u32) {
        let bytes = read_media(filename);

        let parts: Vec<&str> = filename.strip_suffix(".mp4").unwrap().split('_').collect();
        let resolution = parts[0];
        let frames = parts[1].parse::<u32>().unwrap();

        let (width, height) = match resolution {
            "2p" => (2, 2),
            "240p" => (320, 240),
            "2160p" => (3840, 2160),
            _ => panic!("Unknown resolution: {}", resolution),
        };

        let encoded = EncodedMediaData {
            bytes,
            b64_encoded: false,
        };

        (encoded, width, height, frames)
    }

    fn video_metadata(decoded: DecodedMediaData) -> VideoMetadata {
        let Some(DecodedMediaMetadata::Video(metadata)) = decoded.tensor_info.metadata else {
            panic!("missing video metadata");
        };
        metadata
    }

    /// A decode failure that the media loader answers with a 400: not
    /// classified as a host fault.
    fn assert_client_error(error: &anyhow::Error) {
        assert!(
            error
                .chain()
                .all(|cause| cause.downcast_ref::<DynamoError>().is_none()),
            "classified as a host fault: {error:#}"
        );
    }

    #[test]
    fn test_max_alloc_uses_checked_multiplication() {
        assert!(check_max_alloc(224, 224, u64::MAX, u64::MAX).is_err());
    }

    #[test]
    fn test_max_alloc_checks_total_rgb_frame_bytes() {
        assert!(check_max_alloc(2, 2, 10, 120).is_ok());
        assert!(check_max_alloc(2, 2, 10, 119).is_err());
    }

    #[test]
    fn test_unsupported_codec_error_is_actionable() {
        // H.264 fixture: the frontend decodes only VP8/VP9, so opening
        // must fail -- and with the re-encode guidance, not a bare
        // "codec not accepted".
        let bytes = read_media("triangle_240p_10_h264.mp4");
        let encoded = EncodedMediaData {
            bytes,
            b64_encoded: false,
        };
        let decoder = VideoDecoder {
            limits: VideoDecoderLimits::default(),
            fps: None,
            max_frames: None,
            num_frames: Some(2),
            strict: false,
        };

        let err = decoder.decode(encoded).expect_err("h264 must not decode");
        let msg = format!("{err:#}");
        assert!(msg.contains("VP8/VP9"), "no codec guidance in: {msg}");
        assert!(msg.contains("libvpx-vp9"), "no re-encode hint in: {msg}");
    }

    /// H.264 and H.265 are refused from the container alone, strict or not,
    /// as the client's fault (HTTP 400 through the media loader).
    #[test]
    fn test_h264_and_h265_are_client_errors() {
        for (filename, codec) in [
            ("triangle_240p_10_h264.mp4", "H.264"),
            ("triangle_240p_10_h265.mp4", "HEVC"),
        ] {
            for strict in [false, true] {
                let decoder = VideoDecoder {
                    num_frames: Some(2),
                    strict,
                    ..Default::default()
                };
                let error = decoder
                    .decode(EncodedMediaData::from_bytes(read_media(filename)))
                    .expect_err("only VP8 and VP9 decode");
                assert_client_error(&error);
                let msg = format!("{error:#}");
                assert!(msg.contains(codec), "{filename}: {msg}");
                assert!(msg.contains("libvpx-vp9"), "{filename}: {msg}");
            }
        }
    }

    #[test]
    fn test_decode_video_num_frames() {
        let (encoded_data, width, height, _total_frames) = load_test_video("240p_10.mp4");

        let requested_frames = 5u64;
        let decoder = VideoDecoder {
            limits: VideoDecoderLimits::default(),
            fps: None,
            max_frames: None,
            num_frames: Some(requested_frames),
            strict: false,
        };

        let decoded = decoder.decode(encoded_data).unwrap();

        assert_eq!(decoded.tensor_info.shape[0], requested_frames as usize);
        assert_eq!(decoded.tensor_info.shape[1], height as usize);
        assert_eq!(decoded.tensor_info.shape[2], width as usize);
        assert_eq!(decoded.tensor_info.shape[3], 3);
        assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_decode_video_samples_relative_to_nonzero_stream_start() {
        let path = format!(
            "{}/../llm/tests/data/media/webm_nonzero_start_6.webm",
            env!("CARGO_MANIFEST_DIR")
        );
        let bytes =
            std::fs::read(&path).unwrap_or_else(|_| panic!("Failed to read test video: {}", path));
        let decoder = VideoDecoder {
            num_frames: Some(3),
            ..Default::default()
        };

        let decoded = decoder
            .decode(EncodedMediaData {
                bytes,
                b64_encoded: false,
            })
            .unwrap();

        assert_eq!(decoded.tensor_info.shape, vec![3, 224, 224, 3]);
        let Some(DecodedMediaMetadata::Video(metadata)) = decoded.tensor_info.metadata else {
            panic!("missing video metadata");
        };
        assert!((metadata.source_duration - 3.0).abs() < 0.01);
        assert_eq!(metadata.sampled_timestamps.len(), 3);
        for (actual, expected) in metadata.sampled_timestamps.iter().zip([0.0, 1.5, 2.5]) {
            assert!((actual - expected).abs() < 0.01);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_decode_video_uses_video_duration_when_audio_outlasts_video() {
        let path = format!(
            "{}/../llm/tests/data/media/webm_audio_outlasts_video_6.webm",
            env!("CARGO_MANIFEST_DIR")
        );
        let bytes =
            std::fs::read(&path).unwrap_or_else(|_| panic!("Failed to read test video: {}", path));
        let decoder = VideoDecoder {
            num_frames: Some(6),
            ..Default::default()
        };

        let decoded = decoder
            .decode(EncodedMediaData {
                bytes,
                b64_encoded: false,
            })
            .unwrap();

        assert_eq!(decoded.tensor_info.shape, vec![6, 224, 224, 3]);
        let Some(DecodedMediaMetadata::Video(metadata)) = decoded.tensor_info.metadata else {
            panic!("missing video metadata");
        };
        assert!((metadata.source_duration - 3.0).abs() < 0.01);
        assert!(
            (metadata
                .sampled_timestamps
                .last()
                .copied()
                .unwrap_or_default()
                - 2.5)
                .abs()
                < 0.01
        );
    }

    #[test]
    fn test_decode_video_max_frames_clamps_to_short_video() {
        let (encoded_data, width, height, total_frames) = load_test_video("240p_10.mp4");
        let decoder = VideoDecoder {
            max_frames: Some(32),
            ..Default::default()
        };

        let decoded = decoder.decode(encoded_data).unwrap();

        assert_eq!(decoded.tensor_info.shape[0], total_frames as usize);
        assert_eq!(decoded.tensor_info.shape[1], height as usize);
        assert_eq!(decoded.tensor_info.shape[2], width as usize);
        assert_eq!(decoded.tensor_info.shape[3], 3);
    }

    #[test]
    fn test_decode_video_fps_sampling() {
        let (encoded_data, width, height, _total_frames) = load_test_video("240p_100.mp4");

        let target_fps = 0.5f64;
        let decoder = VideoDecoder {
            limits: VideoDecoderLimits::default(),
            fps: Some(target_fps),
            max_frames: None,
            num_frames: None,
            strict: false,
        };

        let decoded = decoder.decode(encoded_data).unwrap();

        // fps * duration calculation - video decoder uses duration from file
        // Source file is at 1fps, should get exactly 50 frames
        assert_eq!(decoded.tensor_info.shape[0], 50);
        assert_eq!(decoded.tensor_info.shape[1], height as usize);
        assert_eq!(decoded.tensor_info.shape[2], width as usize);
        assert_eq!(decoded.tensor_info.shape[3], 3);
        assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
    }

    /// The metadata of a sampled decode, exactly. The values follow from the
    /// sampling rule on a 10 s clip at 1 fps: five targets from 0 to 8.999 s,
    /// each taking the first frame at or after it. They are not taken from a
    /// run of the FFmpeg decoder, which no longer builds here.
    #[test]
    fn test_sampled_decode_reports_exact_metadata() {
        let (encoded_data, ..) = load_test_video("240p_10.mp4");
        let decoder: VideoDecoder = serde_json::from_value(serde_json::json!({
            "num_frames": 5,
            "strict": true,
        }))
        .unwrap();

        let decoded = decoder.decode(encoded_data).unwrap();

        assert_eq!(decoded.tensor_info.shape, vec![5, 240, 320, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.source_fps, 1.0);
        assert_eq!(metadata.source_duration, 10.0);
        assert_eq!(metadata.sampled_timestamps, vec![0.0, 3.0, 5.0, 7.0, 9.0]);
    }

    /// One frame is the frame in the middle of the clip, not the first one:
    /// the first frame at or after half of (3 s - one frame - 1 ms).
    #[cfg(target_os = "linux")]
    #[test]
    fn test_decode_video_single_frame_is_mid_clip() {
        let decoder = VideoDecoder {
            num_frames: Some(1),
            ..Default::default()
        };

        let decoded = decoder
            .decode(EncodedMediaData::from_bytes(read_media(
                "webm_nonzero_start_6.webm",
            )))
            .unwrap();

        assert_eq!(decoded.tensor_info.shape, vec![1, 224, 224, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.source_fps, 2.0);
        assert_eq!(metadata.source_duration, 3.0);
        assert_eq!(metadata.sampled_timestamps, vec![1.5]);
    }

    #[test]
    fn test_sample_error_respects_strict_mode() {
        // Two 16x16 frames followed by two 32x32 frames: the last two are not
        // the size the container declares, so they fail to decode.
        let path = format!(
            "{}/../llm/tests/data/media/dynamic_resolution_4.mp4",
            env!("CARGO_MANIFEST_DIR")
        );
        let bytes = std::fs::read(path).unwrap();
        let decoder = |strict| VideoDecoder {
            num_frames: Some(4),
            strict,
            ..Default::default()
        };

        let decoded = decoder(false)
            .decode(EncodedMediaData::from_bytes(bytes.clone()))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![2, 16, 16, 3]);
        let Some(DecodedMediaMetadata::Video(metadata)) = decoded.tensor_info.metadata else {
            panic!("missing video metadata");
        };
        assert_eq!(metadata.sampled_timestamps, vec![0.0, 0.5]);

        let error = decoder(true)
            .decode(EncodedMediaData::from_bytes(bytes))
            .unwrap_err();
        assert_client_error(&error);
        let error = format!("{error:#}");
        assert!(error.contains("failed to decode the video"), "{error}");
    }

    #[rstest]
    #[case(Some(320 * 240 * 5 * 3), "240p_10.mp4", 5, true, "within limit")]
    #[case(Some(320 * 240 * 2 * 3), "240p_10.mp4", 5, false, "exceeds limit")]
    #[case(Some(2 * 2 * 10 * 3), "2p_10.mp4", 10, true, "exactly at limit")]
    #[case(None, "2160p_10.mp4", 10, true, "no limit")]
    fn test_max_alloc(
        #[case] max_alloc: Option<u64>,
        #[case] video_file: &str,
        #[case] num_frames: u64,
        #[case] should_succeed: bool,
        #[case] test_case: &str,
    ) {
        let (encoded_data, width, height, _) = load_test_video(video_file);

        let decoder = VideoDecoder {
            limits: VideoDecoderLimits { max_alloc },
            fps: None,
            max_frames: None,
            num_frames: Some(num_frames),
            strict: false,
        };

        let result = decoder.decode(encoded_data);

        if should_succeed {
            assert!(
                result.is_ok(),
                "Should decode successfully for case: {test_case}",
            );
            let decoded = result.unwrap();
            assert_eq!(decoded.tensor_info.shape[1], height as usize);
            assert_eq!(decoded.tensor_info.shape[2], width as usize);
            assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
        } else {
            assert!(result.is_err(), "Should fail for case: {}", test_case);
        }
    }

    #[test]
    fn test_conflicting_fps_and_num_frames() {
        let (encoded_data, ..) = load_test_video("240p_10.mp4");

        let decoder = VideoDecoder {
            limits: VideoDecoderLimits::default(),
            fps: Some(2.0f64),
            max_frames: None,
            num_frames: Some(5u64),
            strict: false,
        };

        let result = decoder.decode(encoded_data);
        assert!(
            result.is_err(),
            "Should fail when both fps and num_frames are specified"
        );
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("cannot be specified at the same time"));
    }

    // Unit tests for get_target_times

    #[test]
    fn test_get_target_times() {
        // 10 frames at 1fps over 10s duration
        let times = get_target_times(10u64, 10.0f64, 1.0f64).unwrap();
        assert_eq!(times.len(), 10);

        assert_eq!(times[0].as_secs(), 0.0);

        // Last frame should be less than 9s (10 - 1/1fps - 0.001)
        let last_time = times[9].as_secs();
        assert!(
            last_time < 9.0,
            "Last time should be < 9s, got {}",
            last_time
        );
        assert!(
            last_time > 8.0,
            "Last time should be > 8s, got {}",
            last_time
        );
    }

    /// The targets keep the microsecond grid `video-rs` held them on: a
    /// third of a second is 333333 microseconds, below the nearest `f32`.
    #[test]
    fn test_target_times_keep_the_microsecond_grid() {
        let third = Time::from_secs(1.0 / 3.0);
        assert_eq!(third, Time(333_333));
        assert!(third.as_secs() < 1.0 / 3.0);
        // Half of (3 s - one frame at 2 fps - 1 ms).
        let middle = get_target_times(1, 3.0, 2.0).unwrap();
        assert_eq!(middle, vec![Time(1_249_500)]);
        assert_eq!(middle[0].as_secs(), 1.2495);
    }

    /// For each target in turn, the first frame at or after it, in times
    /// from the first frame; a frame serves one target only.
    #[test]
    fn test_select_frames_takes_the_first_frame_at_or_after_each_target() {
        // Six frames at 2 fps, the first shown at 5 s: 3 s of video.
        let frame_times = [5.0, 5.5, 6.0, 6.5, 7.0, 7.5];
        let select = |requested| {
            let targets = get_target_times(requested, 3.0, 2.0).unwrap();
            select_frames(&frame_times, 5.0, &targets)
        };
        // Targets 0, 1.2495 and 2.499 s.
        assert_eq!(select(3), [0, 3, 5]);
        assert_eq!(select(1), [3]);
        assert_eq!(select(6), [0, 1, 2, 3, 4, 5]);

        // Targets past the last frame select nothing: the frames run out.
        let late = [Time::from_secs(0.0), Time::from_secs(4.0)];
        assert_eq!(select_frames(&frame_times, 5.0, &late), [0]);
        // Two targets before the same frame take that frame and the next.
        let close = [Time::from_secs(0.1), Time::from_secs(0.2)];
        assert_eq!(select_frames(&frame_times, 5.0, &close), [1, 2]);
    }

    /// Times are rounded to `f32` from the crate's `f64` seconds: the nearest
    /// `f32`. The FFmpeg decoder multiplied integer ticks by an `f32` time
    /// base, which can land one `f32` step away. 10 ms in a Matroska file
    /// (1 ms ticks) is such a time.
    #[test]
    fn test_sample_timestamp_is_the_nearest_f32() {
        let now = sample_timestamp(0.010, 0.0);
        assert_eq!(now, f64::from(0.010_f32));
        let before = f64::from(10.0_f32 * (1.0_f32 / 1000.0_f32));
        assert_eq!(
            (before as f32).to_bits() - (now as f32).to_bits(),
            1,
            "{before} vs {now}"
        );

        // Both times are rounded before the subtraction, as before.
        assert_eq!(sample_timestamp(5.5, 5.0), 0.5);
        assert_eq!(
            sample_timestamp(5.1, 5.0),
            f64::from(5.1_f32) - f64::from(5.0_f32)
        );
    }

    #[test]
    fn test_with_runtime_limit_enforcement() {
        let server_limits = VideoDecoderLimits {
            max_alloc: Some(1024),
        };
        let server_config = VideoDecoder {
            limits: server_limits,
            fps: Some(1.0),
            ..Default::default()
        };

        // Runtime config tries to override limits (should be ignored)
        // And sets different FPS (should be accepted)
        let runtime_limits = VideoDecoderLimits {
            max_alloc: Some(999999),
        };
        let runtime_config = VideoDecoder {
            limits: runtime_limits,
            fps: Some(60.0),
            ..Default::default()
        };

        let merged = server_config.with_runtime(Some(&runtime_config));

        // Check that server limits are preserved
        assert_eq!(merged.limits.max_alloc, Some(1024));

        // Check that other fields are overridden
        assert_eq!(merged.fps, Some(60.0));
    }

    /// Only the crate's `Internal` is a host fault (HTTP 500). The other
    /// kinds are the client's video and stay unclassified, so the media
    /// loader answers 400 with its fixed public message.
    #[rstest]
    #[case("internal", true)]
    #[case("unsupported", false)]
    #[case("limit_exceeded", false)]
    #[case("invalid_input", false)]
    fn test_crate_error_classification(#[case] kind: &str, #[case] host_fault: bool) {
        let error = || match kind {
            "internal" => MmError::internal("the cause"),
            "unsupported" => MmError::unsupported("the cause"),
            "limit_exceeded" => MmError::limit_exceeded("the cause"),
            _ => MmError::invalid_input("the cause"),
        };
        for classified in [video_open_error(error()), video_decode_error(error(), true)] {
            let dynamo_error = classified.downcast_ref::<DynamoError>();
            assert_eq!(dynamo_error.is_some(), host_fault, "{kind}: {classified:#}");
            if let Some(dynamo_error) = dynamo_error {
                assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
            }
            // The cause stays in the message, for the log.
            assert!(
                format!("{classified:#}").contains("the cause"),
                "{classified:#}"
            );
        }
    }

    /// The crate reports a missing libvpx as an unsupported video. That is
    /// the host's fault, so it is a 500, and only for that kind of error.
    #[test]
    fn test_missing_libvpx_is_a_host_fault() {
        let missing = || MmError::unsupported("CPU decoding is not available");
        let error = video_decode_error(missing(), false);
        let dynamo_error = error.downcast_ref::<DynamoError>().expect("host fault");
        assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
        assert_client_error(&video_decode_error(missing(), true));
        assert_client_error(&video_decode_error(
            MmError::invalid_input("malformed"),
            false,
        ));
    }

    /// Bytes that are no video are the client's fault, strict or not.
    #[test]
    fn test_not_a_video_is_a_client_error() {
        for bytes in [&b""[..], b"not a video", &[0u8; 64]] {
            for strict in [false, true] {
                let decoder = VideoDecoder {
                    strict,
                    ..Default::default()
                };
                let error = decoder
                    .decode(EncodedMediaData::from_bytes(bytes.to_vec()))
                    .expect_err("not a video");
                assert_client_error(&error);
            }
        }
    }

    /// Only 8-bit 4:2:0 video decodes: 10-bit (VP9 profile 2) and 4:4:4
    /// (profile 1) are refused as the client's fault. Fixtures (FFmpeg 6.1.1):
    /// `ffmpeg -f lavfi -i testsrc2=size=16x16:rate=2 -frames:v 2 -c:v libvpx-vp9
    /// -pix_fmt {yuv420p10le,yuv444p} -g 1 -an -fflags +bitexact -strict -2 out.mp4`.
    #[test]
    fn test_only_8_bit_420_video_decodes() {
        for filename in ["vp9_10bit_2.mp4", "vp9_444_2.mp4"] {
            for strict in [false, true] {
                let error = decode_all(read_media(filename), strict).expect_err(filename);
                assert_client_error(&error);
                let error = format!("{error:#}");
                assert!(error.contains("8-bit 4:2:0"), "{filename}: {error}");
            }
        }
    }

    /// Frames are the bytes FFmpeg's swscale gives. Each value is the XXH3-64
    /// of every frame of the clip as the `ffmpeg` command of FFmpeg 6.1.1
    /// (Ubuntu 24.04, x86-64) writes them:
    /// `ffmpeg -i <clip> -vf scale=flags=area -pix_fmt rgb24 -f rawvideo`,
    /// hashed with python-xxhash. `flags=area` is the scaler flag the FFmpeg
    /// decoder used.
    #[rstest]
    #[case("240p_10.mp4", 0x69e1_7f4c_04ac_cbb8)]
    #[case("triangle_240p_10.mp4", 0x63b8_39e9_e027_4d6f)]
    #[case("webm_nonzero_start_6.webm", 0xf001_4d5c_5130_5a00)]
    #[case("vp9_gop4_faststart_8.mp4", 0x8709_b81d_9e42_e4ec)]
    #[case("2p_10.mp4", 0xdc5a_611f_74d2_9e9e)]
    fn test_pixels_are_those_of_ffmpeg_swscale(#[case] filename: &str, #[case] hash: u64) {
        let decoded = decode_all(read_media(filename), true).unwrap();
        assert_eq!(
            xxhash_rust::xxh3::xxh3_64(&rgb(&decoded)),
            hash,
            "{filename}"
        );
    }

    /// A video of odd height decodes, with the crate's default conversion:
    /// the swscale conversion refuses it. Fixture (FFmpeg 6.1.1):
    /// `ffmpeg -f lavfi -i testsrc2=size=32x32:rate=2 -vf scale=16:17
    /// -frames:v 2 -c:v libvpx-vp9 -g 1 -pix_fmt yuv420p -an -fflags +bitexact
    /// -strict -2 vp9_odd_height_2.mp4`.
    #[test]
    fn test_odd_height_video_decodes() {
        assert_eq!(rgb_conversion(17), RgbConversion::Float);
        assert_eq!(rgb_conversion(16), RgbConversion::Swscale);
        for strict in [false, true] {
            let decoded = decode_all(read_media("vp9_odd_height_2.mp4"), strict).unwrap();
            assert_eq!(decoded.tensor_info.shape, vec![2, 17, 16, 3]);
        }
    }

    /// Eight 16x16 frames at 2 fps with a key frame every four, index first.
    /// Fixture (FFmpeg 6.1.1): `ffmpeg -f lavfi -i testsrc2=size=16x16:rate=2
    /// -frames:v 8 -c:v libvpx-vp9 -g 4 -keyint_min 4 -lag-in-frames 0
    /// -auto-alt-ref 0 -pix_fmt yuv420p -an -movflags +faststart -fflags +bitexact
    /// -strict -2 vp9_gop4_faststart_8.mp4`.
    const GOP_VIDEO: &str = "vp9_gop4_faststart_8.mp4";
    /// Where each packet of [`GOP_VIDEO`] is and how long it is
    /// (`ffprobe -show_packets`). Packets 0 and 4 are the key frames.
    const GOP_PACKETS: [(usize, usize); 8] = [
        (830, 265),
        (1095, 53),
        (1148, 41),
        (1189, 32),
        (1221, 283),
        (1504, 22),
        (1526, 16),
        (1542, 29),
    ];
    const GOP_FRAME_BYTES: usize = 16 * 16 * 3;

    /// Decode every frame, with no allocation limit.
    fn decode_all(bytes: Vec<u8>, strict: bool) -> Result<DecodedMediaData> {
        let decoder = VideoDecoder {
            limits: VideoDecoderLimits { max_alloc: None },
            strict,
            ..Default::default()
        };
        decoder.decode(EncodedMediaData::from_bytes(bytes))
    }

    fn rgb(decoded: &DecodedMediaData) -> Vec<u8> {
        use dynamo_memory::actions::Slice;
        // SAFETY: the test owns the decoded buffer and nothing writes to it.
        unsafe { decoded.data.as_slice().unwrap() }.to_vec()
    }

    /// Not strict, a packet that fails to decode drops the frames from it up
    /// to the next key frame, and decoding goes on there. Each frame kept is
    /// the frame the sound video gives. The FFmpeg decoder dropped one frame
    /// for each failure and decoded the rest of the group from stale
    /// references. Strict, the decode fails as the client's fault.
    #[test]
    fn test_lenient_decode_drops_frames_up_to_the_next_key_frame() {
        let sound = read_media(GOP_VIDEO);
        assert_eq!(sound.len(), GOP_PACKETS[7].0 + GOP_PACKETS[7].1);
        let whole = decode_all(sound.clone(), true).unwrap();
        assert_eq!(whole.tensor_info.shape, vec![8, 16, 16, 3]);
        let whole_rgb = rgb(&whole);
        let whole_times = video_metadata(whole).sampled_timestamps;
        assert_eq!(whole_times, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);

        // (the packet damaged, whether only its first byte, the frames kept)
        let cases: [(usize, bool, &[usize]); 4] = [
            // An inter frame of the first group: the header is refused before
            // libvpx sees it, or libvpx refuses the frame.
            (1, true, &[0, 4, 5, 6, 7]),
            (1, false, &[0, 4, 5, 6, 7]),
            // An inter frame of the last group: no key frame follows.
            (5, true, &[0, 1, 2, 3, 4]),
            // The first key frame: its whole group goes.
            (0, true, &[4, 5, 6, 7]),
        ];
        for (packet, first_byte_only, kept) in cases {
            let (offset, len) = GOP_PACKETS[packet];
            let mut damaged = sound.clone();
            if first_byte_only {
                damaged[offset] = 0;
            } else {
                damaged[offset + 5..offset + len].fill(0);
            }
            let why = format!("packet {packet}, first byte only: {first_byte_only}");

            let decoded = decode_all(damaged.clone(), false).unwrap();
            assert_eq!(
                decoded.tensor_info.shape,
                vec![kept.len(), 16, 16, 3],
                "{why}"
            );
            let kept_rgb: Vec<u8> = kept
                .iter()
                .flat_map(|&frame| {
                    whole_rgb[frame * GOP_FRAME_BYTES..(frame + 1) * GOP_FRAME_BYTES].to_vec()
                })
                .collect();
            assert!(rgb(&decoded) == kept_rgb, "{why}: frames differ");
            let metadata = video_metadata(decoded);
            let kept_times: Vec<f64> = kept.iter().map(|&frame| whole_times[frame]).collect();
            assert_eq!(metadata.sampled_timestamps, kept_times, "{why}");
            // The source is described whole, whatever was kept.
            assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 4.0));

            let error = decode_all(damaged, true).expect_err("strict");
            assert_client_error(&error);
        }
    }

    /// Not strict, an MP4 whose media data is cut short gives the frames
    /// before the cut when its index comes first. Strict, or cut inside the
    /// index, or with the index after the media data, it is refused as the
    /// client's fault.
    #[test]
    fn test_truncated_mp4_keeps_the_frames_before_the_cut_unless_strict() {
        let sound = read_media(GOP_VIDEO);
        let mut cut = sound.clone();
        cut.truncate(GOP_PACKETS[6].0 + 4);

        let decoded = decode_all(cut.clone(), false).unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![6, 16, 16, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!(
            metadata.sampled_timestamps,
            vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        );
        assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 4.0));
        assert_client_error(&decode_all(cut, true).expect_err("strict"));

        // Cut inside the `moov` box.
        let mut no_index = sound;
        no_index.truncate(400);
        // `moov` after the media data: the cut takes the index.
        let mut index_last = read_media("triangle_240p_10.mp4");
        index_last.truncate(index_last.len() - 100);
        for bytes in [no_index, index_last] {
            for strict in [false, true] {
                let error = decode_all(bytes.clone(), strict).expect_err("no index");
                assert_client_error(&error);
            }
        }
    }

    /// A WebM file cut inside its clusters is refused, strict or not.
    #[test]
    fn test_truncated_webm_is_refused() {
        let mut cut = read_media("webm_nonzero_start_6.webm");
        cut.truncate(cut.len() - 2000);
        for strict in [false, true] {
            let error = decode_all(cut.clone(), strict).expect_err("cut WebM");
            assert_client_error(&error);
        }
    }

    /// The MP4 parser refuses what it does not follow, and the decoder has
    /// frame-size limits that `max_alloc` does not lift. FFmpeg opened both
    /// files below.
    #[test]
    fn test_mp4_outside_the_parser_and_the_limits_is_refused() {
        let sound = read_media(GOP_VIDEO);

        // An edit list that plays the media at twice its rate.
        let mut fast = sound.clone();
        let elst = fast.windows(4).position(|w| w == b"elst").unwrap();
        // version and flags, entry count, duration, media time, then the rate.
        let rate = elst + 4 + 4 + 4 + 4 + 4;
        assert_eq!(fast[rate..rate + 4], [0, 1, 0, 0]);
        fast[rate + 1] = 2;

        // A sample entry that declares 8200x16 frames: over the 8192 limit.
        let mut wide = sound;
        let entry = wide.windows(4).position(|w| w == b"vp09").unwrap();
        let width = entry + 4 + 24;
        assert_eq!(wide[width..width + 4], [0, 16, 0, 16]);
        wide[width..width + 2].copy_from_slice(&8200u16.to_be_bytes());

        for (bytes, cause) in [(fast, "rate other than 1"), (wide, "8192x8192")] {
            for strict in [false, true] {
                let error = decode_all(bytes.clone(), strict).expect_err(cause);
                assert_client_error(&error);
                let error = format!("{error:#}");
                assert!(error.contains(cause), "{error}");
            }
        }
    }

    /// The frame rate is the one the container declares, rounded to `f32`.
    /// For WebM it is one frame per `DefaultDuration`, as written: FFmpeg
    /// reduced that to a fraction of small integers, so the FFmpeg decoder
    /// reported 60.0 for a `DefaultDuration` of 16,666,666 ns.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_webm_frame_rate_is_the_declared_one() {
        let mut bytes = read_media("webm_nonzero_start_6.webm");
        // The video track's DefaultDuration: 500,000,000 ns.
        assert_eq!(
            bytes[313..321],
            [0x23, 0xe3, 0x83, 0x84, 0x1d, 0xcd, 0x65, 0x00]
        );
        bytes[317..321].copy_from_slice(&16_666_666u32.to_be_bytes());
        let decoder = VideoDecoder {
            num_frames: Some(1),
            ..Default::default()
        };

        let decoded = decoder.decode(EncodedMediaData::from_bytes(bytes)).unwrap();

        let metadata = video_metadata(decoded);
        assert_eq!(
            metadata.source_fps,
            f64::from((1e9_f64 / 16_666_666.0) as f32)
        );
        assert_ne!(metadata.source_fps, 60.0);
    }

    /// Timestamps of a 10 fps MP4 (10240 ticks a second) are the nearest
    /// `f32` to each frame's time. The FFmpeg decoder multiplied the tick
    /// count by an `f32` time base, which is one `f32` step above for frame 9.
    #[test]
    fn test_mp4_timestamps_are_the_nearest_f32() {
        let decoded = decode_all(read_media("triangle_240p_10.mp4"), true).unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![10, 240, 320, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!((metadata.source_fps, metadata.source_duration), (10.0, 1.0));
        let nearest: Vec<f64> = (0..10)
            .map(|frame| f64::from((f64::from(frame) / 10.0) as f32))
            .collect();
        assert_eq!(metadata.sampled_timestamps, nearest);

        let before = 9216.0_f32 * (1.0_f32 / 10240.0_f32);
        assert_eq!(metadata.sampled_timestamps[9], f64::from(0.9_f32));
        assert_eq!(before.to_bits() - 0.9_f32.to_bits(), 1, "{before}");
    }
}
