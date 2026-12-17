// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend video decoding: the driver around `dynamo_multimodal::video_decode`.
//!
//! The frontend decodes a video in place of the worker's engine, so the
//! worker must get what the engine's own video loader would have decoded.
//! Which frames that loader keeps, what it takes the clip to be and what it
//! does with a damaged file are the engine's rules, and they come from
//! `dynamo-multimodal`. What is decided here is the driver's: whether to
//! decode strictly, the codecs and the limits, and the error class.

use std::sync::Once;

use anyhow::Result;
use dynamo_multimodal::MmError;
use dynamo_multimodal::video::sample::{FrameRule, LinspaceFrames, VllmLoaderOptions, plan_frames};
use dynamo_multimodal::video_decode::{
    LoaderFacts, LoaderLibrary, RgbConversion, Video, VideoBackend, VideoCodec, VideoCodecs,
    VideoDecodeLimits, VideoInfo, cpu_decoder_unavailable,
};
use dynamo_runtime::error::{DynamoError, ErrorType};
use ndarray::Array4;
use serde::{Deserialize, Serialize};

use super::Decoder;
use crate::media::{DecodedMediaData, EncodedMediaData, decoders::DecodedMediaMetadata};
use dynamo_model_card::media_config::{VideoDecoder, VideoLoader};

/// The codecs the frontend decodes: the royalty-free ones, on the CPU. H.264
/// and H.265 are refused; the backends decode them in hardware.
const ACCEPTED_CODECS: VideoCodecs = VideoCodecs::only(&[VideoCodec::Vp8, VideoCodec::Vp9]);

/// How decoded YUV becomes RGB. It depends on the height of the video.
///
/// Even height: as FFmpeg's swscale converts it
/// (`RgbConversion::Swscale`: the bytes of FFmpeg 6.1 on x86-64, by the
/// bitstream's BT.601 or BT.709 tag), because swscale is what the engines'
/// loaders convert with. vLLM's default loader reads frames through OpenCV,
/// which converts to BGR24 with swscale (`SWS_BICUBIC`,
/// `cap_ffmpeg_impl.hpp`) before vLLM swaps the channels; SGLang's and
/// vLLM's torchcodec return swscale's RGB24. Without a change of size the
/// scaler flag selects no filter: swscale takes its unscaled YUV 4:2:0 to
/// RGB path for frames of even height, of any width. The frames are the
/// bytes of the engine's loader.
///
/// Odd height: the crate's own conversion (`RgbConversion::Float`: the
/// BT.601 or BT.709 equations, by the same tag). The frames are then NOT the
/// bytes of the engine's loader. Swscale converts a frame of odd height with
/// its scaler, which interpolates the chroma, and OpenCV and torchcodec ask
/// it for different filters, so they return different pixels for the same
/// frame. The crate reproduces neither, and its `Swscale` refuses such a
/// video. The frontend decodes it all the same, because the worker's own
/// loader accepts it: a request that succeeds without frontend decoding
/// must not fail with it. The frames show the same picture with small
/// differences in pixel values. On photo clips of odd height they differed
/// from OpenCV's frames by about 1 level of 255 on average, which is also
/// how far OpenCV's are from torchcodec's, and by more where the color
/// changes sharply (opencv-python-headless 5.1.0.95, torchcodec 0.17.0).
/// A model's reading of the content is expected to be resilient to that,
/// but its output is not guaranteed to equal the output without frontend
/// decoding.
fn rgb_conversion(height: u32) -> RgbConversion {
    if height.is_multiple_of(2) {
        RgbConversion::Swscale
    } else {
        RgbConversion::Float
    }
}

/// What the worker's engine would have got from its own video loader next to
/// the frames: the clip as the loader's library reports it, and which of its
/// frames these are. vLLM's loader returns the same four values as `fps`,
/// `duration`, `frames_indices` and `total_num_frames` (v0.35.0,
/// `VideoLoader.create_hf_metadata` in `vllm/multimodal/video.py`). The
/// field names and their order are the wire format
/// (`dynamo_frontend_protocols::worker::decoded_media::DecodedVideoMetadata`)
/// and part of the video content hash.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct VideoMetadata {
    /// Frames per second of the clip.
    pub(crate) source_fps: f64,
    /// Seconds the clip lasts.
    pub(crate) source_duration: f64,
    /// `frames_indices[i] / source_fps`: the time the engines give a frame.
    /// For workers that predate `frames_indices`, which take
    /// `round(timestamp * source_fps)` and so get the same indices.
    // TODO(v1.11): remove when v1.8 workers leave the N-2 window.
    pub(crate) sampled_timestamps: Vec<f64>,
    /// The source frame of each frame sent, in display order from 0.
    pub(crate) frames_indices: Vec<u64>,
    /// How many frames the engine's loader takes the clip to have. vLLM's
    /// count is the container's, which can be above or below the frames
    /// the video has (`VideoInfo::loader_facts`).
    pub(crate) total_num_frames: u64,
}

/// The most frames a decoder's options keep. `max_frames` is Dynamo's older
/// name for the bound that vLLM calls `num_frames`; with both set, the lower
/// one holds.
fn frame_bound(decoder: &VideoDecoder) -> Option<u64> {
    match (decoder.num_frames, decoder.max_frames) {
        (Some(num_frames), Some(max_frames)) => Some(num_frames.min(max_frames)),
        (num_frames, max_frames) => num_frames.or(max_frames),
    }
}

/// A decoder's sampling options as the `video` map of vLLM's
/// `media_io_kwargs`.
fn vllm_loader_options(decoder: &VideoDecoder) -> VllmLoaderOptions {
    VllmLoaderOptions {
        num_frames: frame_bound(decoder).map(|n| i64::try_from(n).unwrap_or(i64::MAX)),
        fps: decoder.fps,
    }
}

/// The clip as the engine's video loader takes it to be, and the frames that
/// loader keeps of it for these options.
///
/// vLLM's default loader (`opencv`): the frame count, rate and duration that
/// OpenCV reports, and `VideoBackend.compute_frames_index_to_sample` over
/// the worker's and the request's options as `VideoMediaIO` merges them.
/// The count is the container's (an MP4's samples, a WebM's `Duration`
/// times its rate), so the plan can name a frame that the video does not
/// have; `decode_video` says what happens to it.
///
/// SGLang's loader (`load_video` in `srt/multimodal/media_io.py`, v1.0.0, on
/// torchcodec) keeps no frames itself: it hands the model's processor the
/// whole clip, and the processor picks. So the frontend sends the whole
/// clip, as torchcodec reports it, and the processor then picks from it what
/// it would pick in SGLang alone. SGLang has no options for this; the
/// frontend's are bounds of its own on what it decodes and sends, with a
/// request's in place of the worker's. When one binds, the frames are spread
/// by index as SGLang's `sample_video_frames` spreads them (same file), and
/// SGLang's processor then samples a second time, over frames that are no
/// longer the source clip. That result is not SGLang's own; the media README
/// says what differs and what would fix it.
fn loader_plan(
    config: &VideoDecoder,
    info: &VideoInfo,
) -> dynamo_multimodal::Result<(LoaderFacts, Vec<u64>)> {
    match config.loader {
        VideoLoader::Vllm => {
            let options = vllm_loader_options(config);
            let (deployment, request) = match &config.deployment {
                Some(deployment) => (vllm_loader_options(deployment), options),
                None => (options, VllmLoaderOptions::default()),
            };
            let facts = info.loader_facts(LoaderLibrary::OpenCv);
            let rule = FrameRule::Linspace(LinspaceFrames::vllm(&deployment, &request)?);
            let indices = plan_frames(&rule, facts.total_frames, facts.fps, Some(facts.duration))?;
            Ok((facts, indices))
        }
        VideoLoader::Sglang => {
            let facts = info.loader_facts(LoaderLibrary::TorchCodec);
            let num_frames = frame_bound(config).filter(|bound| *bound > 0);
            let rule = match config.fps.filter(|fps| *fps > 0.0) {
                Some(fps) => LinspaceFrames::sglang(fps, num_frames.unwrap_or(u64::MAX), facts.fps),
                None => LinspaceFrames {
                    num_frames,
                    fps: None,
                },
            };
            // `sample_video_frames` takes the duration to be frames over rate.
            let indices = plan_frames(
                &FrameRule::Linspace(rule),
                facts.total_frames,
                facts.fps,
                None,
            )?;
            Ok((facts, indices))
        }
    }
}

/// What the frontend lets the crate decode: VP8 and VP9, on the CPU, with at
/// most `max_alloc` bytes of RGB output, which the crate checks for the
/// frames asked for before it decodes any. The crate's other limits keep
/// their defaults (8192 x 8192 frames, a 512 MiB WebM / Matroska file).
fn decode_limits(max_alloc: u64) -> VideoDecodeLimits {
    let mut limits = VideoDecodeLimits::default();
    limits.codecs = ACCEPTED_CODECS;
    limits.backend = VideoBackend::Cpu;
    limits.max_output_bytes = usize::try_from(max_alloc).unwrap_or(usize::MAX);
    limits
}

/// Warn once, when a model that takes video is loaded, if no video can be
/// decoded on this host: the crate loads its CPU decoder (libvpx) at run time.
pub(crate) fn warn_if_libvpx_unavailable() {
    static WARNING: Once = Once::new();
    if let Some(reason) = cpu_decoder_unavailable() {
        WARNING.call_once(|| {
            tracing::warn!(
                %reason,
                "frontend video decoding is enabled, but the CPU video decoder is \
                 unavailable; video requests will fail"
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
/// [`video_open_error`]. The crate reports a host without its CPU decoder as
/// an unsupported video; `cpu_decoder_unavailable` is its answer to whether
/// this host is one (`dynamo_multimodal::video_decode::cpu_decoder_unavailable`),
/// and that is a host fault too.
fn video_decode_error(error: MmError, cpu_decoder_unavailable: Option<String>) -> anyhow::Error {
    match (error, cpu_decoder_unavailable) {
        (error @ MmError::Internal { .. }, _) => {
            host_fault(format!("failed to decode the video: {error}"))
        }
        (error @ MmError::Unsupported { .. }, Some(reason)) => host_fault(format!(
            "failed to decode the video: the CPU video decoder is unavailable ({reason}): {error}"
        )),
        (error, _) => anyhow::Error::new(error).context("failed to decode the video"),
    }
}

fn decode_video(config: &VideoDecoder, bytes: Vec<u8>) -> Result<DecodedMediaData> {
    let limits = decode_limits(config.limits.max_alloc.unwrap_or(u64::MAX));
    // Not strict is vLLM's default loader: an MP4 whose media data is cut
    // short is the frames that arrived, and a frame that cannot be read is
    // left out. SGLang's loader has no partial result (`load_video` fails,
    // and torchcodec's `get_frames_at` raises), so it is always strict.
    let strict = config.strict || config.loader == VideoLoader::Sglang;
    let video = if strict {
        Video::open(&bytes, &limits)
    } else {
        Video::open_lenient(&bytes, &limits)
    }
    .map_err(video_open_error)?;
    let info = video.info();
    let (facts, indices) =
        loader_plan(config, &info).map_err(|error| video_decode_error(error, None))?;
    let conversion = rgb_conversion(info.height);
    if conversion != RgbConversion::Swscale {
        tracing::debug!(
            width = info.width,
            height = info.height,
            "Video of odd height: decoded with the crate's own color conversion, not byte-equal to the engine loader's frames"
        );
    }

    let (frames, frames_indices) = if strict {
        // Fails on the first frame that does not decode. A planned frame
        // past the last frame of the video fails too (`InvalidInput`):
        // vLLM's frame count is one above the frames for an MP4 whose edit
        // list cuts a frame, and for a WebM whose first frame comes half a
        // frame or more after 0. Both are the client's error.
        let frames = video
            .decode_with(&indices, None, &limits, conversion)
            .map_err(|error| video_decode_error(error, cpu_decoder_unavailable()))?;
        (frames, indices)
    } else {
        // Keeps the frames that decoded. A frame that fails takes the
        // requested frames after it with it, up to the next key frame. A
        // planned frame past the last frame of the video is left out, as
        // vLLM's reader skips a frame it cannot grab.
        let kept = video
            .decode_lenient(&indices, None, &limits, conversion)
            .map_err(|error| video_decode_error(error, cpu_decoder_unavailable()))?;
        if let Some(error) = &kept.first_failure {
            tracing::debug!(
                %error,
                dropped = kept.dropped,
                "Skipping video frames that failed to decode"
            );
        }
        (kept.frames, kept.indices)
    };

    let shape = (frames_indices.len(), frames.height(), frames.width(), 3);
    let array = Array4::from_shape_vec(shape, frames.into_rgb())?;
    let mut decoded: DecodedMediaData = array.try_into()?;
    decoded.tensor_info.metadata = Some(DecodedMediaMetadata::Video(VideoMetadata {
        source_fps: facts.fps,
        source_duration: facts.duration,
        sampled_timestamps: frames_indices
            .iter()
            .map(|&index| index as f64 / facts.fps)
            .collect(),
        frames_indices,
        total_num_frames: facts.total_frames,
    }));
    Ok(decoded)
}

impl Decoder for VideoDecoder {
    fn with_runtime(&self, runtime: Option<&Self>) -> Self {
        match runtime {
            Some(r) => {
                let mut d = r.clone();
                d.limits.clone_from(&self.limits);
                d.loader = self.loader;
                // The engine's loader merges the two sets of options itself.
                d.deployment = Some(Box::new(self.clone()));
                d
            }
            None => self.clone(),
        }
    }

    fn decode(&self, data: EncodedMediaData) -> Result<DecodedMediaData> {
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
            num_frames: Some(2),
            ..Default::default()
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

    /// `num_frames` frames spread over the clip by index:
    /// `np.linspace(0, total - 1, n, dtype=int)`, as vLLM v0.35.0's
    /// `VideoBackend.compute_frames_index_to_sample` picks them.
    #[test]
    fn test_decode_video_num_frames() {
        let (encoded_data, width, height, _total_frames) = load_test_video("240p_10.mp4");

        let requested_frames = 5u64;
        let decoder = VideoDecoder {
            num_frames: Some(requested_frames),
            ..Default::default()
        };

        let decoded = decoder.decode(encoded_data).unwrap();

        assert_eq!(decoded.tensor_info.shape[0], requested_frames as usize);
        assert_eq!(decoded.tensor_info.shape[1], height as usize);
        assert_eq!(decoded.tensor_info.shape[2], width as usize);
        assert_eq!(decoded.tensor_info.shape[3], 3);
        assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
        // linspace(0, 9, 5) is 0, 2.25, 4.5, 6.75, 9.
        assert_eq!(video_metadata(decoded).frames_indices, [0, 2, 4, 6, 9]);
    }

    /// What vLLM's default loader returns for Dynamo's two WebM fixtures.
    /// The frame indices are the `frames_indices` that vLLM v0.35.0's
    /// `VideoBackend.load_bytes` returned for the same file and options
    /// (opencv-python-headless 5.1.0.95), with the deployment's `num_frames`
    /// at 32 as Dynamo's vLLM worker sets it. The count, rate and duration
    /// are what its `get_video_metadata` returned. Both are recorded in
    /// `dynamo-multimodal` (`tests/video_engine_loader.rs`,
    /// `tests/fixtures/video_decode/loader_facts.txt`).
    ///
    /// The first clip starts 5 s into its container and the audio of the
    /// second outlasts its video: neither changes the result, because the
    /// loader counts frames and does not read times.
    #[cfg(target_os = "linux")]
    #[rstest]
    #[case("webm_nonzero_start_6.webm", serde_json::json!({"num_frames": 3}), &[0, 2, 5])]
    #[case("webm_nonzero_start_6.webm", serde_json::json!({"fps": 1.0}), &[0, 2, 5])]
    #[case("webm_audio_outlasts_video_6.webm", serde_json::json!({}), &[0, 1, 2, 3, 4, 5])]
    fn test_frames_and_metadata_are_those_of_the_vllm_loader(
        #[case] filename: &str,
        #[case] request: serde_json::Value,
        #[case] frames_indices: &[u64],
    ) {
        let deployment = VideoDecoder {
            max_frames: Some(32),
            ..Default::default()
        };
        let request: VideoDecoder = serde_json::from_value(request).unwrap();

        let decoded = deployment
            .with_runtime(Some(&request))
            .decode(EncodedMediaData::from_bytes(read_media(filename)))
            .unwrap();

        assert_eq!(
            decoded.tensor_info.shape,
            vec![frames_indices.len(), 224, 224, 3]
        );
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.frames_indices, frames_indices);
        assert_eq!(metadata.total_num_frames, 6);
        assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 3.0));
        // The legacy field: each frame's index over the rate.
        let times: Vec<f64> = frames_indices.iter().map(|&i| i as f64 / 2.0).collect();
        assert_eq!(metadata.sampled_timestamps, times);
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

    /// `fps` is an upper bound next to `num_frames`, which is 32 when nobody
    /// sets it (vLLM v0.35.0, `VideoMediaIO.__init__`): the loader keeps
    /// `min(num_frames, total, floor(duration * fps))` frames
    /// (`VideoBackend.compute_frames_index_to_sample`). The clip has 100
    /// frames at 1 fps.
    #[rstest]
    // floor(100 s * 0.5) is 50, over the default of 32.
    #[case(serde_json::json!({"fps": 0.5}), 32)]
    // `num_frames` 0 sets no bound, as vLLM's -1.
    #[case(serde_json::json!({"fps": 0.5, "num_frames": 0}), 50)]
    #[case(serde_json::json!({"fps": 0.5, "num_frames": 64}), 50)]
    #[case(serde_json::json!({"fps": 0.5, "num_frames": 8}), 8)]
    #[case(serde_json::json!({"fps": 0.05, "num_frames": 8}), 5)]
    // An `fps` that leaves less than one frame still keeps one.
    #[case(serde_json::json!({"fps": 0.001}), 1)]
    fn test_decode_video_fps_sampling(#[case] options: serde_json::Value, #[case] kept: usize) {
        let (encoded_data, width, height, total_frames) = load_test_video("240p_100.mp4");
        let decoder: VideoDecoder = serde_json::from_value(options).unwrap();

        let decoded = decoder.decode(encoded_data).unwrap();

        assert_eq!(
            decoded.tensor_info.shape,
            vec![kept, height as usize, width as usize, 3]
        );
        assert_eq!(decoded.tensor_info.dtype, DataType::UINT8);
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.total_num_frames, u64::from(total_frames));
        assert_eq!(
            (metadata.source_fps, metadata.source_duration),
            (1.0, 100.0)
        );
        // The first and the last frame of the clip are always the ends.
        assert_eq!(metadata.frames_indices[0], 0);
        if kept > 1 {
            assert_eq!(metadata.frames_indices[kept - 1], 99);
        }
    }

    /// A request's options merge into the worker's as vLLM merges them
    /// (v0.35.0, `VideoMediaIO.merge_kwargs` and `VideoMediaIO.__init__`): a
    /// request key replaces the worker's; a request with `num_frames` and no
    /// `fps` drops the worker's `fps`; one with `fps` and no `num_frames`
    /// drops the worker's `num_frames`, which is then 32. The crate checks
    /// the merge against vLLM's own code; this checks that both sets of
    /// options reach it. The clip has 10 frames at 1 fps.
    #[rstest]
    // (the worker's options, the request's, the frames kept)
    #[case(serde_json::json!({"max_frames": 4}), None, &[0, 3, 6, 9])]
    #[case(serde_json::json!({"max_frames": 4}), Some(serde_json::json!({"num_frames": 2})), &[0, 9])]
    // The worker's bound of 4 is dropped: floor(10 s * 0.5) = 5 frames.
    #[case(serde_json::json!({"max_frames": 4}), Some(serde_json::json!({"fps": 0.5})), &[0, 2, 4, 6, 9])]
    // A request that sets neither key keeps the worker's.
    #[case(serde_json::json!({"max_frames": 4}), Some(serde_json::json!({"strict": true})), &[0, 3, 6, 9])]
    // The worker's rate is dropped: 8 frames, not floor(10 s * 0.2) = 2.
    #[case(
        serde_json::json!({"max_frames": 4, "fps": 0.2}),
        Some(serde_json::json!({"num_frames": 8})),
        &[0, 1, 2, 3, 5, 6, 7, 9]
    )]
    #[case(serde_json::json!({"max_frames": 4, "fps": 0.2}), None, &[0, 9])]
    // `max_frames` and `num_frames` name one bound: the lower one holds.
    #[case(serde_json::json!({"max_frames": 4, "num_frames": 3}), None, &[0, 4, 9])]
    fn test_request_options_merge_into_the_workers_as_in_vllm(
        #[case] deployment: serde_json::Value,
        #[case] request: Option<serde_json::Value>,
        #[case] frames_indices: &[u64],
    ) {
        let (encoded_data, ..) = load_test_video("240p_10.mp4");
        let deployment: VideoDecoder = serde_json::from_value(deployment).unwrap();
        let request: Option<VideoDecoder> =
            request.map(|request| serde_json::from_value(request).unwrap());

        let decoded = deployment
            .with_runtime(request.as_ref())
            .decode(encoded_data)
            .unwrap();

        assert_eq!(video_metadata(decoded).frames_indices, frames_indices);
    }

    /// The metadata of a sampled decode, exactly: what vLLM's loader reports
    /// (`VideoLoader.create_hf_metadata`) for a 10 s clip of 10 frames of
    /// which it keeps five.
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
        assert_eq!(metadata.frames_indices, vec![0, 2, 4, 6, 9]);
        assert_eq!(metadata.total_num_frames, 10);
        assert_eq!(metadata.sampled_timestamps, vec![0.0, 2.0, 4.0, 6.0, 9.0]);
    }

    /// One frame is the first frame of the clip: `np.linspace(0, total - 1,
    /// 1, dtype=int)` is `[0]`.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_decode_video_single_frame_is_the_first_frame() {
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
        assert_eq!(metadata.frames_indices, vec![0]);
        assert_eq!(metadata.sampled_timestamps, vec![0.0]);
    }

    /// A worker that predates `frames_indices` rebuilds the indices and the
    /// frame count from the legacy fields (`_normalize_frontend_metadata` in
    /// `components/src/dynamo/common/multimodal/video_loader.py` up to
    /// v1.8): `round(timestamp * fps)` for each frame, and the largest of
    /// the frames sent, `round(duration * fps)` and the last index plus one.
    /// It must get what the frontend sends a newer worker.
    #[rstest]
    #[case("240p_100.mp4", serde_json::json!({}))]
    #[case("240p_100.mp4", serde_json::json!({"num_frames": 7}))]
    #[case("240p_100.mp4", serde_json::json!({"fps": 0.13, "num_frames": 0}))]
    #[case("240p_10.mp4", serde_json::json!({"num_frames": 1}))]
    #[case("triangle_240p_10.mp4", serde_json::json!({"num_frames": 3}))]
    #[case("triangle_240p_10.mp4", serde_json::json!({}))]
    #[case("webm_nonzero_start_6.webm", serde_json::json!({"num_frames": 4}))]
    #[case("vp9_gop4_faststart_8.mp4", serde_json::json!({"num_frames": 5}))]
    fn test_legacy_fields_give_an_older_worker_the_same_indices(
        #[case] filename: &str,
        #[case] options: serde_json::Value,
    ) {
        let decoder: VideoDecoder = serde_json::from_value(options).unwrap();
        let decoded = decoder
            .decode(EncodedMediaData::from_bytes(read_media(filename)))
            .unwrap();
        let frame_count = decoded.tensor_info.shape[0] as u64;
        let metadata = video_metadata(decoded);
        assert!(metadata.source_fps > 0.0 && metadata.source_duration > 0.0);
        assert_eq!(metadata.sampled_timestamps.len() as u64, frame_count);

        let rebuilt: Vec<u64> = metadata
            .sampled_timestamps
            .iter()
            .map(|timestamp| (timestamp * metadata.source_fps).round_ties_even() as u64)
            .collect();
        assert_eq!(rebuilt, metadata.frames_indices);
        let total = frame_count
            .max((metadata.source_duration * metadata.source_fps).round_ties_even() as u64)
            .max(rebuilt.last().unwrap() + 1);
        assert_eq!(total, metadata.total_num_frames);
    }

    /// Two 16x16 frames followed by two 32x32 frames. A frame of another
    /// size than the container declares is not a frame that fails to decode:
    /// no engine loader returns fewer frames for it. vLLM v0.35.0's loader on
    /// OpenCV returns four 16x16 frames (the larger ones scaled) and
    /// torchcodec fails. The crate does not scale, so the decode fails,
    /// strict or not, as the client's fault.
    #[test]
    fn test_resolution_change_fails_the_decode() {
        let bytes = read_media("dynamic_resolution_4.mp4");
        for strict in [false, true] {
            let decoder = VideoDecoder {
                num_frames: Some(4),
                strict,
                ..Default::default()
            };
            let error = decoder
                .decode(EncodedMediaData::from_bytes(bytes.clone()))
                .unwrap_err();
            assert_client_error(&error);
            let error = format!("{error:#}");
            assert!(error.contains("failed to decode the video"), "{error}");
        }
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
            num_frames: Some(num_frames),
            ..Default::default()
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
        // The worker's own options stay at hand for the engine's merge.
        assert_eq!(merged.deployment.unwrap().fps, Some(1.0));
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
        for classified in [video_open_error(error()), video_decode_error(error(), None)] {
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
        let reason = || Some("libvpx is not installed".to_string());
        let error = video_decode_error(missing(), reason());
        let dynamo_error = error.downcast_ref::<DynamoError>().expect("host fault");
        assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
        assert!(format!("{error:#}").contains("libvpx is not installed"));
        assert_client_error(&video_decode_error(missing(), None));
        assert_client_error(&video_decode_error(
            MmError::invalid_input("malformed"),
            reason(),
        ));
        // The tests decode, so this host has the decoder.
        assert_eq!(cpu_decoder_unavailable(), None);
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

    /// Frames are the bytes vLLM's default video loader returns. Each value
    /// is the XXH3-64 (python-xxhash 4.1.0) of every frame of the clip, read
    /// as vLLM v0.35.0's `OpenCVVideoBackendMixin` reads frames, with
    /// opencv-python-headless 5.1.0.95 (its own FFmpeg: libavcodec 63.1,
    /// swscale 10.1) on x86-64: `cv2.VideoCapture(io.BytesIO(data),
    /// cv2.CAP_FFMPEG, [])`, `grab`, `retrieve`, then
    /// `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.
    ///
    /// The first five values are also what the `ffmpeg` command of FFmpeg
    /// 6.1.1 writes (`ffmpeg -i <clip> -vf scale=flags=area -pix_fmt rgb24
    /// -f rawvideo`), so two FFmpeg majors and two scaler flags agree.
    #[rstest]
    #[case("240p_10.mp4", 0x69e1_7f4c_04ac_cbb8)]
    #[case("triangle_240p_10.mp4", 0x63b8_39e9_e027_4d6f)]
    #[case("webm_nonzero_start_6.webm", 0xf001_4d5c_5130_5a00)]
    #[case("vp9_gop4_faststart_8.mp4", 0x8709_b81d_9e42_e4ec)]
    #[case("2p_10.mp4", 0xdc5a_611f_74d2_9e9e)]
    #[case("webm_audio_outlasts_video_6.webm", 0x8f4f_0e38_8d9e_5e06)]
    #[case("240p_100.mp4", 0x5a72_e6ce_2be9_27a4)]
    fn test_pixels_are_those_of_the_vllm_loader(#[case] filename: &str, #[case] hash: u64) {
        // No bound, so that every frame is decoded.
        let decoder = VideoDecoder {
            limits: VideoDecoderLimits { max_alloc: None },
            num_frames: Some(0),
            strict: true,
            ..Default::default()
        };
        let decoded = decoder
            .decode(EncodedMediaData::from_bytes(read_media(filename)))
            .unwrap();
        assert_eq!(
            xxhash_rust::xxh3::xxh3_64(&rgb(&decoded)),
            hash,
            "{filename}"
        );
    }

    /// A video of odd height decodes, strict or not, with the crate's own
    /// color conversion (`rgb_conversion`). The worker's own loader accepts
    /// such a video, so the frontend does not refuse it. The frames are not
    /// the bytes of an engine's loader: the loader libraries convert such
    /// frames with FFmpeg's scaler, OpenCV and torchcodec return different
    /// pixels for the same frame, and `dynamo-multimodal` reproduces
    /// neither. For this clip, 1193 of the 1632 samples differ from the
    /// frames that vLLM v0.35.0's loader reads (opencv-python-headless
    /// 5.1.0.95), by up to 48 levels, and 1258 from torchcodec 0.17.0's, by
    /// up to 49. The value is the XXH3-64 of the crate's two frames: it pins
    /// the frontend's own output, not an engine's. Fixture (FFmpeg 6.1.1),
    /// 16x17: `ffmpeg -f lavfi -i testsrc2=size=32x32:rate=2 -vf scale=16:17
    /// -frames:v 2 -c:v libvpx-vp9 -g 1 -pix_fmt yuv420p -an -fflags +bitexact
    /// -strict -2 vp9_odd_height_2.mp4`.
    #[test]
    fn test_odd_height_video_decodes_with_the_crates_conversion() {
        assert_eq!(rgb_conversion(17), RgbConversion::Float);
        assert_eq!(rgb_conversion(240), RgbConversion::Swscale);
        for strict in [false, true] {
            let decoded =
                decode_all(read_media("vp9_odd_height_2.mp4"), strict).expect("odd height");
            assert_eq!(
                decoded.tensor_info.shape,
                vec![2, 17, 16, 3],
                "strict {strict}"
            );
            assert_eq!(
                xxhash_rust::xxh3::xxh3_64(&rgb(&decoded)),
                0xf99e_ffb0_f6c6_eb33,
                "strict {strict}"
            );
        }
    }

    /// vLLM's frame count is the container's, which can be above the frames
    /// the video has. OpenCV counts the seven samples of this MP4, and its
    /// edit list cuts one, so the video has six frames (32x32, 10 fps; the
    /// file is `vp9_cut_one.mp4` of `dynamo-multimodal`). vLLM plans over
    /// seven frames, and its reader leaves out the frame it cannot grab.
    /// Each case is what vLLM v0.35.0's `VideoMediaIO.load_bytes` returned
    /// for this file on opencv-python-headless 5.1.0.95, with the worker's
    /// `num_frames` at 32 and the request's options: `total_num_frames` 7,
    /// `duration` 0.7, the `frames_indices`, and the frames as the crate's
    /// `content_hash_bytes` (recorded in `dynamo-multimodal`,
    /// `tests/video_engine_loader.rs`).
    ///
    /// Strict, the planned frame that the video does not have fails the
    /// request as the client's fault (HTTP 400 through the media loader),
    /// as a frame that does not decode does.
    #[rstest]
    #[case(serde_json::json!({}), &[0, 1, 2, 3, 4, 5], 18_368_647_740_197_191_754)]
    #[case(serde_json::json!({"num_frames": 3}), &[0, 3], 13_451_369_579_490_228_220)]
    #[case(serde_json::json!({"fps": 5.0}), &[0, 3], 13_451_369_579_490_228_220)]
    fn test_frame_count_above_the_frames_is_vllms(
        #[case] request: serde_json::Value,
        #[case] frames_indices: &[u64],
        #[case] hash: u64,
    ) {
        let deployment = VideoDecoder {
            max_frames: Some(32),
            ..Default::default()
        };
        let request: VideoDecoder = serde_json::from_value(request).unwrap();
        let decoder = deployment.with_runtime(Some(&request));
        let bytes = read_media("vp9_cut_one_6.mp4");

        let decoded = decoder
            .decode(EncodedMediaData::from_bytes(bytes.clone()))
            .unwrap();
        assert_eq!(
            decoded.tensor_info.shape,
            vec![frames_indices.len(), 32, 32, 3]
        );
        assert_eq!(dynamo_multimodal::content_hash_bytes(&rgb(&decoded)), hash);
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.frames_indices, frames_indices);
        assert_eq!(metadata.total_num_frames, 7);
        assert_eq!((metadata.source_fps, metadata.source_duration), (10.0, 0.7));

        let strict = VideoDecoder {
            strict: true,
            ..decoder
        };
        let error = strict
            .decode(EncodedMediaData::from_bytes(bytes))
            .expect_err("a planned frame past the last one");
        assert_client_error(&error);
        assert!(
            error.chain().any(|cause| matches!(
                cause.downcast_ref::<MmError>(),
                Some(MmError::InvalidInput { .. })
            )),
            "{error:#}"
        );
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
    /// to the next key frame, and decoding goes on there, as vLLM v0.35.0's
    /// default loader skips a frame it cannot read and returns the others
    /// with their indices (`_read_frames_no_recovery`). Each frame kept is
    /// the frame the sound video gives. Strict, the decode fails as the
    /// client's fault.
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
            let kept_indices: Vec<u64> = kept.iter().map(|&frame| frame as u64).collect();
            assert_eq!(metadata.frames_indices, kept_indices, "{why}");
            // The source is described whole, whatever was kept.
            assert_eq!(metadata.total_num_frames, 8);
            assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 4.0));

            let error = decode_all(damaged, true).expect_err("strict");
            assert_client_error(&error);
        }
    }

    /// Not strict, an MP4 whose media data is cut short is the frames that
    /// arrived whole, when its index comes first: the video is described as
    /// those six frames, as vLLM v0.35.0's loader on OpenCV lowers its frame
    /// count to the frames it can read. Strict, or cut inside the index, or
    /// with the index after the media data, it is refused as the client's
    /// fault.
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
        assert_eq!(metadata.frames_indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(metadata.total_num_frames, 6);
        assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 3.0));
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

    /// The frame rate of a WebM is the one OpenCV reports, which is FFmpeg's:
    /// one frame per `DefaultDuration`, as the nearest fraction with terms
    /// up to 30000 (FFmpeg's `matroska_parse_tracks`). A `DefaultDuration`
    /// of 16,666,666 ns is 60 fps, not 60.0000024.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_webm_frame_rate_is_the_one_ffmpeg_reports() {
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
        assert_eq!(metadata.source_fps, 60.0);
        assert_eq!(metadata.source_duration, 6.0 / 60.0);
    }

    fn sglang_decoder(options: serde_json::Value) -> VideoDecoder {
        VideoDecoder {
            loader: VideoLoader::Sglang,
            ..serde_json::from_value(options).unwrap()
        }
    }

    /// SGLang's loader hands the model's processor the whole clip
    /// (`load_video` in `srt/multimodal/media_io.py` returns the decoder,
    /// v1.0.0),
    /// so a clip within the worker's bound is sent whole, described as
    /// torchcodec reports it: 6 frames, 2 fps and 3 s for the WebM fixture
    /// (recorded with torchcodec 0.17.0 in `dynamo-multimodal`,
    /// `tests/fixtures/video_decode/loader_facts.txt`).
    #[cfg(target_os = "linux")]
    #[test]
    fn test_sglang_gets_the_whole_clip_as_torchcodec_reports_it() {
        let decoded = sglang_decoder(serde_json::json!({"max_frames": 32}))
            .decode(EncodedMediaData::from_bytes(read_media(
                "webm_nonzero_start_6.webm",
            )))
            .unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![6, 224, 224, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.frames_indices, [0, 1, 2, 3, 4, 5]);
        assert_eq!(metadata.total_num_frames, 6);
        assert_eq!((metadata.source_fps, metadata.source_duration), (2.0, 3.0));

        // No bound at all is also the whole clip.
        let (encoded_data, ..) = load_test_video("240p_100.mp4");
        let decoded = sglang_decoder(serde_json::json!({}))
            .decode(encoded_data)
            .unwrap();
        let metadata = video_metadata(decoded);
        assert_eq!(metadata.frames_indices, (0..100).collect::<Vec<u64>>());
        assert_eq!(metadata.total_num_frames, 100);
    }

    /// When an option bounds what the frontend sends an SGLang worker, the
    /// frames are spread over the clip by index, with the arithmetic of
    /// SGLang's `sample_video_frames(video, desired_fps, max_frames)`
    /// (`srt/multimodal/media_io.py`, v1.0.0): `min(max_frames, total,
    /// floor(total / fps * min(desired_fps, fps)))` frames, at least one, at
    /// `np.linspace(0, total - 1, n, dtype=int)`. The clip has 100 frames at
    /// 1 fps. The metadata still describes the whole clip.
    #[rstest]
    #[case(serde_json::json!({"max_frames": 32}), 32)]
    #[case(serde_json::json!({"num_frames": 5}), 5)]
    #[case(serde_json::json!({"fps": 0.5, "max_frames": 32}), 32)]
    #[case(serde_json::json!({"fps": 0.1, "max_frames": 32}), 10)]
    #[case(serde_json::json!({"fps": 0.1}), 10)]
    // A rate above the clip's own keeps the clip's.
    #[case(serde_json::json!({"fps": 30.0, "max_frames": 200}), 100)]
    fn test_sglang_bounds_spread_frames_by_index(
        #[case] options: serde_json::Value,
        #[case] kept: usize,
    ) {
        let (encoded_data, ..) = load_test_video("240p_100.mp4");
        let decoded = sglang_decoder(options).decode(encoded_data).unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![kept, 240, 320, 3]);
        let metadata = video_metadata(decoded);
        // numpy's linspace: start + i * step, truncated.
        let step = 99.0 / (kept as f64 - 1.0);
        let linspace: Vec<u64> = (0..kept)
            .map(|i| {
                if i + 1 == kept {
                    99
                } else {
                    (i as f64 * step) as u64
                }
            })
            .collect();
        assert_eq!(metadata.frames_indices, linspace);
        assert_eq!(metadata.total_num_frames, 100);
        assert_eq!(
            (metadata.source_fps, metadata.source_duration),
            (1.0, 100.0)
        );
    }

    /// SGLang's loader has no partial result: a file its library cannot read
    /// whole fails the request, whatever `strict` says. The same damaged
    /// files give frames for vLLM's loader when not strict (the lenient and
    /// the truncated MP4 tests).
    #[test]
    fn test_sglang_decode_is_always_strict() {
        let sound = read_media(GOP_VIDEO);
        let mut damaged = sound.clone();
        damaged[GOP_PACKETS[1].0] = 0;
        let mut cut = sound;
        cut.truncate(GOP_PACKETS[6].0 + 4);
        for bytes in [damaged, cut] {
            for strict in [false, true] {
                let decoder = VideoDecoder {
                    limits: VideoDecoderLimits { max_alloc: None },
                    strict,
                    loader: VideoLoader::Sglang,
                    ..Default::default()
                };
                let error = decoder
                    .decode(EncodedMediaData::from_bytes(bytes.clone()))
                    .expect_err("no partial result");
                assert_client_error(&error);
            }
        }
    }

    /// For SGLang a request's options take the place of the worker's, as
    /// `media_io_kwargs` always did in the frontend: SGLang has no merge
    /// rule to follow. The loader stays the worker's.
    #[test]
    fn test_sglang_request_options_replace_the_workers() {
        let deployment = sglang_decoder(serde_json::json!({"max_frames": 4}));
        let indices = |request: Option<serde_json::Value>| {
            let request: Option<VideoDecoder> =
                request.map(|request| serde_json::from_value(request).unwrap());
            let merged = deployment.with_runtime(request.as_ref());
            assert_eq!(merged.loader, VideoLoader::Sglang);
            let (encoded_data, ..) = load_test_video("240p_10.mp4");
            video_metadata(merged.decode(encoded_data).unwrap()).frames_indices
        };
        assert_eq!(indices(None), [0, 3, 6, 9]);
        assert_eq!(indices(Some(serde_json::json!({"num_frames": 2}))), [0, 9]);
        // No bound in the request: the whole clip.
        assert_eq!(
            indices(Some(serde_json::json!({}))),
            (0..10).collect::<Vec<u64>>()
        );
    }

    /// The worker names the engine loader in its runtime data. A worker
    /// that predates the key gets vLLM's. A name this frontend does not know
    /// turns video decoding off, and leaves image decoding on.
    #[test]
    fn test_the_worker_names_its_video_loader() {
        use dynamo_model_card::local_model::runtime_config::{
            FRONTEND_VIDEO_LOADER_RUNTIME_KEY, ModelRuntimeConfig,
        };
        use dynamo_model_card::media_config::MediaDecoder;

        let configured = |name: Option<&str>| {
            let mut runtime_config = ModelRuntimeConfig::default();
            if let Some(name) = name {
                runtime_config
                    .set_engine_specific(FRONTEND_VIDEO_LOADER_RUNTIME_KEY, name)
                    .unwrap();
            }
            let mut media_decoder: MediaDecoder = serde_json::from_value(
                serde_json::json!({"image": {}, "video": {"max_frames": 32}}),
            )
            .unwrap();
            crate::media::set_video_loader(&mut media_decoder, &runtime_config);
            assert!(media_decoder.image.is_some());
            media_decoder.video.map(|video| video.loader)
        };
        assert_eq!(configured(None), Some(VideoLoader::Vllm));
        assert_eq!(configured(Some("vllm")), Some(VideoLoader::Vllm));
        assert_eq!(configured(Some("sglang")), Some(VideoLoader::Sglang));
        assert_eq!(configured(Some("another-engine")), None);

        // Without a video decoder there is nothing to configure.
        let mut images_only = MediaDecoder::default();
        crate::media::set_video_loader(&mut images_only, &ModelRuntimeConfig::default());
        assert!(images_only.video.is_none());
    }

    /// Every frame of a 10 fps MP4: the rate and the duration as OpenCV
    /// reports them, without a detour through `f32`, and each legacy
    /// timestamp the frame's index over the rate.
    #[test]
    fn test_whole_clip_metadata_is_exact() {
        let decoded = decode_all(read_media("triangle_240p_10.mp4"), true).unwrap();
        assert_eq!(decoded.tensor_info.shape, vec![10, 240, 320, 3]);
        let metadata = video_metadata(decoded);
        assert_eq!((metadata.source_fps, metadata.source_duration), (10.0, 1.0));
        assert_eq!(metadata.frames_indices, (0..10).collect::<Vec<u64>>());
        assert_eq!(metadata.total_num_frames, 10);
        let times: Vec<f64> = (0..10).map(|frame| f64::from(frame) / 10.0).collect();
        assert_eq!(metadata.sampled_timestamps, times);
    }
}
