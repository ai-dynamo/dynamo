// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::os::fd::AsRawFd;

use anyhow::Result;
use dynamo_multimodal::video::{VideoOptions, resolve_num_frames};
use dynamo_runtime::error::{DynamoError, ErrorType};
use ffmpeg_next::Rational;
use memfile::{CreateOptions, MemFile, Seal};
use ndarray::Array4;
use serde::{Deserialize, Serialize};
use video_rs::Time;

use super::Decoder;
use crate::media::{DecodedMediaData, EncodedMediaData, decoders::DecodedMediaMetadata};
use dynamo_model_card::media_config::VideoDecoder;

/// Small time buffer (seconds) to avoid edge cases when seeking near frame boundaries
const FRAME_TIME_BUFFER_SECS: f64 = 0.001;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub(crate) struct VideoMetadata {
    pub(crate) source_fps: f64,
    pub(crate) source_duration: f64,
    pub(crate) sampled_timestamps: Vec<f64>,
}

struct SourceVideoTiming {
    start_time_secs: f64,
    duration_secs: f64,
}

fn get_source_timing_from_video_packets(
    input_path: &str,
    stream_index: usize,
    stream_time_base: Rational,
    frame_rate: f64,
    total_frames: u64,
) -> Result<SourceVideoTiming> {
    // Packet timing requires reading to EOF. Keep that scan on a separate
    // demuxer so decoding starts from a fresh context instead of seeking a
    // Matroska stream after its longer audio track has been consumed.
    let mut input = ffmpeg_next::format::input(input_path).map_err(video_open_error)?;
    let mut first_pts = None;
    let mut max_pts = None;
    let mut max_packet_end = None;

    for (stream, packet) in input.packets() {
        if stream.index() != stream_index {
            continue;
        }

        let Some(pts) = packet.pts() else {
            continue;
        };
        first_pts = Some(first_pts.map_or(pts, |first_pts: i64| first_pts.min(pts)));
        max_pts = Some(max_pts.map_or(pts, |max_pts: i64| max_pts.max(pts)));

        if packet.duration() > 0 {
            let packet_end = pts.saturating_add(packet.duration());
            max_packet_end = Some(max_packet_end.map_or(packet_end, |max_packet_end: i64| {
                max_packet_end.max(packet_end)
            }));
        }
    }

    let frame_count_duration = if frame_rate > 0.0 {
        total_frames as f64 / frame_rate
    } else {
        0.0
    };
    let (Some(first_pts), Some(max_pts)) = (first_pts, max_pts) else {
        return Ok(SourceVideoTiming {
            start_time_secs: 0.0,
            duration_secs: frame_count_duration,
        });
    };

    let start_time_secs = Time::new(Some(first_pts), stream_time_base).as_secs() as f64;
    let pts_duration =
        Time::new(Some(max_pts.saturating_sub(first_pts)), stream_time_base).as_secs() as f64;
    let packet_duration = max_packet_end
        .map(|end| {
            Time::new(Some(end.saturating_sub(first_pts)), stream_time_base).as_secs() as f64
        })
        .filter(|duration| *duration > 0.0);

    Ok(SourceVideoTiming {
        start_time_secs,
        duration_secs: select_video_duration_secs(
            pts_duration,
            packet_duration,
            frame_rate,
            frame_count_duration,
        ),
    })
}

/// Selects packet or frame-count duration without overriding a valid PTS span.
fn select_video_duration_secs(
    pts_duration: f64,
    packet_duration: Option<f64>,
    frame_rate: f64,
    frame_count_duration: f64,
) -> f64 {
    if pts_duration <= 0.0 {
        // Collapsed/missing PTS do not describe the video's extent. Use the
        // stronger available endpoint or frame-count estimate in that case.
        return packet_duration
            .unwrap_or_default()
            .max(frame_count_duration);
    }

    packet_duration
        .filter(|duration| *duration > pts_duration)
        .unwrap_or_else(|| {
            if frame_rate > 0.0 {
                pts_duration + 1.0 / frame_rate
            } else {
                pts_duration
            }
        })
}

/// The number of frames to sample from a video of `duration_secs` seconds.
/// `total_frames` is the count that the container declares; 0 means that it
/// declares none, and the count is then the duration at `frame_rate`.
///
/// `dynamo-multimodal` owns the rule: `fps` gives `trunc(duration * fps)`,
/// `num_frames` gives itself, and neither gives every frame. `max_frames` caps
/// the result, which is at least 1. It is an error to ask for more frames than
/// the video holds, to sample by `fps` without a duration, or to pass an `fps`
/// that is not positive and finite, or a `max_frames` or `num_frames` of 0.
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

    let options = VideoOptions {
        fps: config.fps,
        max_frames: config.max_frames,
        num_frames: config.num_frames,
    };
    Ok(resolve_num_frames(&options, duration_secs, total_frames)?)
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

fn get_frame_timestamp(frame: &ffmpeg_next::frame::Video, time_base: Rational) -> Result<f64> {
    anyhow::ensure!(!frame.is_corrupt(), "Frame is corrupt");

    // get timestamp from frame metadata: best_effort_timestamp or pts from ffmpeg
    let best_effort_pts = frame.timestamp();
    let pts = frame.pts();

    match best_effort_pts.or(pts) {
        Some(ts) => Ok(Time::new(Some(ts), time_base).as_secs() as f64),
        None => anyhow::bail!("No timestamp found (both best_effort_pts and pts are None)"),
    }
}

fn get_sample_timestamp(
    config: &VideoDecoder,
    frame: &ffmpeg_next::frame::Video,
    time_base: Rational,
) -> Result<Option<f64>> {
    match get_frame_timestamp(frame, time_base) {
        Ok(timestamp) => Ok(Some(timestamp)),
        Err(error) if config.strict => Err(error.context("FFmpeg frame timestamp error")),
        Err(error) => {
            tracing::debug!(%error, "Skipping video frame without a usable timestamp");
            Ok(None)
        }
    }
}

fn handle_sample_error(
    config: &VideoDecoder,
    target_index: &mut usize,
    target_count: usize,
    error: anyhow::Error,
) -> Result<bool> {
    if config.strict {
        return Err(error);
    }

    tracing::debug!(%error, target_index = *target_index, "Skipping failed video sample");
    *target_index += 1;
    Ok(*target_index == target_count)
}

fn copy_rgb_frame(frame: &ffmpeg_next::frame::Video, output_buffer: &mut [u8]) -> Result<()> {
    let width = frame.width();
    let height = frame.height();
    let row_bytes = width as usize * 3;
    anyhow::ensure!(
        output_buffer.len() == row_bytes * height as usize,
        "Invalid RGB output buffer size"
    );

    let stride = frame.stride(0);
    anyhow::ensure!(stride >= row_bytes, "FFmpeg RGB frame stride is too small");
    let rgb_data = frame.data(0);
    anyhow::ensure!(
        rgb_data.len() >= stride * height as usize,
        "FFmpeg RGB frame data is truncated"
    );
    for row in 0..height as usize {
        let source_offset = row * stride;
        let output_offset = row * row_bytes;
        output_buffer[output_offset..output_offset + row_bytes]
            .copy_from_slice(&rgb_data[source_offset..source_offset + row_bytes]);
    }
    Ok(())
}

fn convert_ffmpeg_frame_to_rgb(
    scaler: &mut ffmpeg_next::software::scaling::Context,
    decoded_frame: &ffmpeg_next::frame::Video,
    rgb_frame: &mut ffmpeg_next::frame::Video,
    output_buffer: &mut [u8],
) -> Result<()> {
    scaler.run(decoded_frame, rgb_frame)?;
    copy_rgb_frame(rgb_frame, output_buffer)
}

fn video_open_error(error: ffmpeg_next::Error) -> anyhow::Error {
    if let Some(error) = ffmpeg_host_fault("open the video for decoding", &error) {
        return error;
    }
    anyhow::anyhow!(
        "failed to open the video for decoding: {error}. If the input uses a \
         codec other than VP8/VP9 (e.g. H.264 or H.265), note this \
         frontend decoder's in-tree FFmpeg decodes only VP8/VP9 -- \
         re-encode to VP9, e.g. `ffmpeg -i input.mp4 -c:v libvpx-vp9 -an \
         output.webm`, or send it to the backend, where H.264/H.265 \
         decode in hardware via NVDEC. Otherwise the input may be \
         malformed or not a video."
    )
}

/// Preserve explicit resource, access, and FFmpeg internal failures as host faults.
/// EIO is ambiguous: the Matroska demuxer also uses it for truncated client input.
fn ffmpeg_host_fault(action: &str, error: &ffmpeg_next::Error) -> Option<anyhow::Error> {
    let host_fault = match error {
        ffmpeg_next::Error::Bug | ffmpeg_next::Error::Bug2 => true,
        ffmpeg_next::Error::Other { errno } => matches!(
            *errno,
            libc::ENOMEM | libc::EMFILE | libc::ENFILE | libc::EACCES | libc::EPERM
        ),
        _ => false,
    };
    host_fault.then(|| {
        DynamoError::builder()
            .error_type(ErrorType::Internal)
            .message(format!("FFmpeg failed to {action}: {error}"))
            .build()
            .into()
    })
}

/// Staging the bytes in a memfd fails only on host faults (for example, file
/// descriptor exhaustion), never because of the client's media, so keep it a 500.
fn memfile_error(error: std::io::Error) -> anyhow::Error {
    DynamoError::builder()
        .error_type(ErrorType::Internal)
        .message(format!(
            "failed to stage the video in an in-memory file: {error}"
        ))
        .build()
        .into()
}

fn decode_video(config: &VideoDecoder, bytes: Vec<u8>) -> Result<DecodedMediaData> {
    use ffmpeg_next::codec::context::Context;
    use ffmpeg_next::software::scaling::{Context as ScalingContext, Flags};
    use ffmpeg_next::util::format::pixel::Pixel;

    let mut mem_file = MemFile::create("video", CreateOptions::new().allow_sealing(true))
        .map_err(memfile_error)?;
    mem_file.write_all(&bytes).map_err(memfile_error)?;
    drop(bytes);
    mem_file
        .add_seals(Seal::Write | Seal::Shrink | Seal::Grow)
        .map_err(memfile_error)?;
    let fd_path = format!("/proc/self/fd/{}", mem_file.as_raw_fd());
    let mut input = ffmpeg_next::format::input(&fd_path).map_err(video_open_error)?;
    let (stream_index, stream_time_base, stream_duration, source_fps, total_frames, parameters) = {
        let input_stream = input
            .streams()
            .best(ffmpeg_next::media::Type::Video)
            .ok_or_else(|| anyhow::anyhow!("FFmpeg could not find a video stream"))?;
        let stream_time_base = input_stream.time_base();
        let frame_rate = input_stream.rate();
        anyhow::ensure!(
            frame_rate.denominator() > 0,
            "Cannot determine the video frame rate"
        );
        (
            input_stream.index(),
            stream_time_base,
            input_stream.duration(),
            (frame_rate.numerator() as f32 / frame_rate.denominator() as f32) as f64,
            input_stream.frames().max(0) as u64,
            input_stream.parameters(),
        )
    };
    let source_timing = if stream_duration > 0 {
        SourceVideoTiming {
            start_time_secs: 0.0,
            duration_secs: Time::new(Some(stream_duration), stream_time_base).as_secs() as f64,
        }
    } else {
        get_source_timing_from_video_packets(
            &fd_path,
            stream_index,
            stream_time_base,
            source_fps,
            total_frames,
        )?
    };

    // Duration and frame count come from file metadata and might be inaccurate.
    let requested_frames = get_num_requested_frames(
        config,
        source_timing.duration_secs,
        source_fps,
        total_frames,
    )?;
    let mut decoder_context = Context::new();
    decoder_context.set_time_base(stream_time_base);
    decoder_context
        .set_parameters(parameters)
        .map_err(|error| {
            ffmpeg_host_fault("set the decoder parameters", &error)
                .unwrap_or_else(|| anyhow::Error::from(error))
        })?;
    let mut decoder = decoder_context
        .decoder()
        .video()
        .map_err(video_open_error)?;
    let decoder_time_base = decoder.time_base();
    let (width, height) = (decoder.width(), decoder.height());
    anyhow::ensure!(
        width > 0 && height > 0,
        "Invalid video dimensions {width}x{height}"
    );

    let max_alloc = config.limits.max_alloc.unwrap_or(u64::MAX);
    check_max_alloc(width, height, requested_frames, max_alloc)?;
    let target_times = get_target_times(requested_frames, source_timing.duration_secs, source_fps)?;

    let frame_size = width as usize * height as usize * 3;
    let mut all_frames = vec![0u8; requested_frames as usize * frame_size];
    let mut sampled_timestamps = Vec::with_capacity(requested_frames as usize);
    let mut target_index = 0usize;
    let mut decoded_frame = ffmpeg_next::frame::Video::empty();
    let mut rgb_frame = ffmpeg_next::frame::Video::empty();
    let mut scaler = ScalingContext::get(
        decoder.format(),
        width,
        height,
        Pixel::RGB24,
        width,
        height,
        Flags::AREA,
    )?;

    let mut receive_frames = |decoder: &mut ffmpeg_next::decoder::Video,
                              target_index: &mut usize,
                              sampled_timestamps: &mut Vec<f64>|
     -> Result<bool> {
        loop {
            match decoder.receive_frame(&mut decoded_frame) {
                Ok(()) => {
                    let timestamp =
                        match get_sample_timestamp(config, &decoded_frame, decoder_time_base)? {
                            Some(timestamp) => timestamp - source_timing.start_time_secs,
                            None => continue,
                        };
                    if timestamp < target_times[*target_index].as_secs() as f64 {
                        continue;
                    }

                    let offset = sampled_timestamps.len() * frame_size;
                    if let Err(error) = convert_ffmpeg_frame_to_rgb(
                        &mut scaler,
                        &decoded_frame,
                        &mut rgb_frame,
                        &mut all_frames[offset..offset + frame_size],
                    ) {
                        if let Some(ffmpeg_error) = error.downcast_ref::<ffmpeg_next::Error>()
                            && let Some(error) =
                                ffmpeg_host_fault("convert a frame to RGB", ffmpeg_error)
                        {
                            return Err(error);
                        }
                        let error = anyhow::anyhow!(
                            "FFmpeg RGB conversion error at timestamp {timestamp:.3}s: {error:?}"
                        );
                        if handle_sample_error(config, target_index, target_times.len(), error)? {
                            return Ok(true);
                        }
                        continue;
                    }
                    sampled_timestamps.push(timestamp);
                    *target_index += 1;
                    if *target_index == target_times.len() {
                        return Ok(true);
                    }
                }
                Err(ffmpeg_next::Error::Other {
                    errno: ffmpeg_next::error::EAGAIN,
                })
                | Err(ffmpeg_next::Error::Eof) => return Ok(false),
                Err(error) => {
                    if let Some(error) = ffmpeg_host_fault("decode a frame", &error) {
                        return Err(error);
                    }
                    let error = anyhow::anyhow!("FFmpeg frame decode error: {error:?}");
                    if handle_sample_error(config, target_index, target_times.len(), error)? {
                        return Ok(true);
                    }
                    return Ok(false);
                }
            }
        }
    };

    let mut finished = false;
    for (stream, mut packet) in input.packets() {
        if stream.index() != stream_index {
            continue;
        }
        packet.rescale_ts(stream.time_base(), decoder_time_base);
        if let Err(error) = decoder.send_packet(&packet) {
            if let Some(error) = ffmpeg_host_fault("send a packet to the decoder", &error) {
                return Err(error);
            }
            let error = anyhow::anyhow!("FFmpeg packet decode error: {error:?}");
            if handle_sample_error(config, &mut target_index, target_times.len(), error)? {
                finished = true;
                break;
            }
            continue;
        }
        if receive_frames(&mut decoder, &mut target_index, &mut sampled_timestamps)? {
            finished = true;
            break;
        }
    }

    if !finished {
        match decoder.send_eof() {
            Ok(()) => {
                finished =
                    receive_frames(&mut decoder, &mut target_index, &mut sampled_timestamps)?;
            }
            Err(error) => {
                if let Some(error) = ffmpeg_host_fault("flush the decoder", &error) {
                    return Err(error);
                }
                let error = anyhow::anyhow!("FFmpeg decoder flush error: {error:?}");
                finished =
                    handle_sample_error(config, &mut target_index, target_times.len(), error)?;
            }
        }
    }
    anyhow::ensure!(
        !config.strict || finished,
        "FFmpeg reached end of video after decoding {} of {requested_frames} requested frames",
        sampled_timestamps.len()
    );

    let num_frames_decoded = sampled_timestamps.len();
    anyhow::ensure!(
        num_frames_decoded > 0,
        "Failed to decode any frames, check for video corruption"
    );
    all_frames.truncate(num_frames_decoded * frame_size);

    let shape = (num_frames_decoded, height as usize, width as usize, 3);
    let array = Array4::from_shape_vec(shape, all_frames)?;
    let mut decoded: DecodedMediaData = array.try_into()?;
    decoded.tensor_info.metadata = Some(DecodedMediaMetadata::Video(VideoMetadata {
        source_fps,
        source_duration: source_timing.duration_secs,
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
    use video_rs::Location;

    /// Load test video and parse expected dimensions from filename.
    /// Filename format: "{resolution}_{frames}.mp4" (e.g., "240p_10.mp4" -> 320x240, 10 frames)
    /// Fixtures are VP9-in-mp4: the in-tree ffmpeg only decodes a narrow
    /// allowlist (VP8/VP9), so H.264 fixtures would not decode. Regenerate with
    /// `ffmpeg -f lavfi -i testsrc2=size=WxH:rate=1 -frames:v N -c:v libvpx-vp9 -g 1 -strict -2 {resolution}_{frames}.mp4`.
    fn load_test_video(filename: &str) -> (EncodedMediaData, u32, u32, u32) {
        let path = format!(
            "{}/../llm/tests/data/media/{}",
            env!("CARGO_MANIFEST_DIR"),
            filename
        );
        let bytes =
            std::fs::read(&path).unwrap_or_else(|_| panic!("Failed to read test video: {}", path));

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

    fn decode_reference_with_video_rs(
        bytes: &[u8],
        requested_frames: u64,
    ) -> Result<(Vec<u8>, Vec<f64>)> {
        let mut mem_file = MemFile::create("video", CreateOptions::new().allow_sealing(true))?;
        mem_file.write_all(bytes)?;
        mem_file.add_seals(Seal::Write | Seal::Shrink | Seal::Grow)?;
        let location = Location::File(format!("/proc/self/fd/{}", mem_file.as_raw_fd()).into());
        let mut decoder = video_rs::decode::Decoder::new(location)?;
        let target_times = get_target_times(
            requested_frames,
            decoder.duration()?.as_secs() as f64,
            decoder.frame_rate() as f64,
        )?;
        let (width, height) = decoder.size();
        let frame_size = width as usize * height as usize * 3;
        let mut frames = vec![0; requested_frames as usize * frame_size];
        let mut sampled_timestamps = Vec::with_capacity(requested_frames as usize);
        let mut target_index = 0;
        let time_base = decoder.time_base();

        for result in decoder.decode_raw_iter() {
            let frame = result?;
            let timestamp = get_frame_timestamp(&frame, time_base)?;
            if timestamp < target_times[target_index].as_secs() as f64 {
                continue;
            }
            let output = &mut frames[target_index * frame_size..(target_index + 1) * frame_size];
            copy_rgb_frame(&frame, output)?;
            sampled_timestamps.push(timestamp);
            target_index += 1;
            if target_index == target_times.len() {
                break;
            }
        }

        anyhow::ensure!(
            target_index == target_times.len(),
            "video-rs reference decoded {target_index} of {requested_frames} requested frames"
        );
        Ok((frames, sampled_timestamps))
    }

    #[test]
    fn test_select_video_duration_uses_frame_count_when_pts_collapse() {
        assert_eq!(select_video_duration_secs(0.0, None, 2.0, 3.0), 3.0);
        assert_eq!(select_video_duration_secs(0.0, Some(0.5), 2.0, 3.0), 3.0);
    }

    #[test]
    fn test_select_video_duration_does_not_override_pts_extent_with_frame_rate_estimate() {
        // A known variable-rate extent is more reliable than a contradictory
        // stream frame-rate estimate.
        assert_eq!(select_video_duration_secs(2.0, Some(2.25), 2.0, 10.0), 2.25);
    }

    fn sampling(
        fps: Option<f64>,
        max_frames: Option<u64>,
        num_frames: Option<u64>,
    ) -> VideoDecoder {
        VideoDecoder {
            fps,
            max_frames,
            num_frames,
            ..Default::default()
        }
    }

    #[test]
    fn test_requested_frames_follow_the_sampling_options() {
        // The options, then the duration, frame rate and declared frame count.
        for (config, duration_secs, frame_rate, total_frames, expected) in [
            // fps: the duration times the rate, truncated, and at least 1.
            (sampling(Some(2.0), None, None), 10.0, 30.0, 300, 20),
            (sampling(Some(2.0), None, None), 3.9, 30.0, 300, 7),
            (sampling(Some(1.0), None, None), 0.4, 30.0, 300, 1),
            (sampling(Some(30.0), None, None), 10.0, 30.0, 300, 300),
            // max_frames caps fps sampling and the every-frame default.
            (sampling(Some(2.0), Some(5), None), 10.0, 30.0, 300, 5),
            (sampling(Some(60.0), Some(300), None), 10.0, 30.0, 300, 300),
            (sampling(None, Some(5), None), 10.0, 30.0, 300, 5),
            (sampling(None, Some(500), None), 10.0, 30.0, 300, 300),
            // num_frames, else every frame.
            (sampling(None, None, Some(8)), 10.0, 30.0, 300, 8),
            (sampling(None, None, Some(300)), 10.0, 30.0, 300, 300),
            (sampling(None, None, None), 10.0, 30.0, 300, 300),
            // No declared frame count: the duration at the frame rate.
            (sampling(None, None, None), 10.0, 30.0, 0, 300),
            (sampling(None, None, Some(8)), 2.5, 24.0, 0, 8),
            (sampling(Some(2.0), None, None), 2.5, 24.0, 0, 5),
            // Without fps the duration is not needed.
            (sampling(None, None, Some(8)), 0.0, 0.0, 300, 8),
        ] {
            assert_eq!(
                get_num_requested_frames(&config, duration_secs, frame_rate, total_frames).unwrap(),
                expected,
                "{config:?} {duration_secs} {frame_rate} {total_frames}"
            );
        }
    }

    #[test]
    fn test_requested_frames_refuse_what_the_video_cannot_give() {
        for (config, duration_secs, frame_rate, total_frames) in [
            // No frame count, and nothing to estimate it from.
            (sampling(None, None, None), 0.0, 30.0, 0),
            (sampling(None, None, None), 10.0, 0.0, 0),
            (sampling(None, None, None), 0.01, 30.0, 0),
            // fps sampling needs the duration.
            (sampling(Some(2.0), None, None), 0.0, 30.0, 300),
            (sampling(Some(2.0), None, None), f64::NAN, 30.0, 300),
            // More frames than the video holds.
            (sampling(Some(60.0), None, None), 10.0, 30.0, 300),
            (sampling(None, None, Some(301)), 10.0, 30.0, 300),
            (sampling(Some(60.0), Some(301), None), 10.0, 30.0, 300),
        ] {
            assert!(
                get_num_requested_frames(&config, duration_secs, frame_rate, total_frames).is_err(),
                "{config:?} {duration_secs} {frame_rate} {total_frames}"
            );
        }
        assert_eq!(
            get_num_requested_frames(&sampling(None, None, None), 0.0, 30.0, 0)
                .unwrap_err()
                .to_string(),
            "Cannot determine the video frame count"
        );
    }

    /// Before this decoder took `dynamo-multimodal`'s rule, each of these
    /// options gave one frame, and an infinite `fps` or duration gave
    /// `max_frames` frames.
    #[test]
    fn test_requested_frames_refuse_degenerate_options() {
        for (config, duration_secs) in [
            (sampling(Some(0.0), None, None), 10.0),
            (sampling(Some(-1.0), None, None), 10.0),
            (sampling(Some(f64::NAN), None, None), 10.0),
            (sampling(Some(f64::INFINITY), Some(5), None), 10.0),
            (sampling(Some(2.0), Some(5), None), f64::INFINITY),
            (sampling(None, Some(0), None), 10.0),
            (sampling(Some(2.0), Some(0), None), 10.0),
            (sampling(None, None, Some(0)), 10.0),
        ] {
            assert!(
                get_num_requested_frames(&config, duration_secs, 30.0, 300).is_err(),
                "{config:?} {duration_secs}"
            );
        }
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
        // H.264 fixture: the in-tree FFmpeg decodes only VP8/VP9, so opening
        // must fail -- and with the re-encode guidance, not ffmpeg's bare
        // "Decoder not found".
        let path = format!(
            "{}/../llm/tests/data/media/triangle_240p_10_h264.mp4",
            env!("CARGO_MANIFEST_DIR")
        );
        let bytes = std::fs::read(&path).expect("h264 fixture must exist");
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

    #[test]
    fn test_sampled_decode_matches_video_rs() {
        use dynamo_memory::actions::Slice;

        let (encoded_data, ..) = load_test_video("240p_10.mp4");
        let bytes = encoded_data.into_bytes().unwrap();
        let requested_frames = 5;
        let decoder: VideoDecoder = serde_json::from_value(serde_json::json!({
            "num_frames": requested_frames,
            "strict": true,
        }))
        .unwrap();

        let decoded = decoder
            .decode(EncodedMediaData::from_bytes(bytes.clone()))
            .unwrap();
        let (reference_frames, reference_timestamps) =
            decode_reference_with_video_rs(&bytes, requested_frames).unwrap();

        let decoded_frames = unsafe { decoded.data.as_slice().unwrap() };
        assert_eq!(decoded_frames, reference_frames);
        let Some(DecodedMediaMetadata::Video(metadata)) = decoded.tensor_info.metadata else {
            panic!("missing video metadata");
        };
        assert_eq!(metadata.sampled_timestamps, reference_timestamps);
    }

    #[test]
    fn test_sample_error_respects_strict_mode() {
        // Two 16x16 frames followed by two 32x32 frames trigger swscale's InputChanged error.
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
            .unwrap_err()
            .to_string();
        assert!(error.contains("FFmpeg RGB conversion error"), "{error}");
    }

    #[test]
    fn test_timestamp_error_respects_strict_mode() {
        let frame = ffmpeg_next::frame::Video::empty();
        let time_base = Rational::new(1, 1);
        let decoder = |strict| VideoDecoder {
            strict,
            ..Default::default()
        };

        assert!(
            get_sample_timestamp(&decoder(false), &frame, time_base)
                .unwrap()
                .is_none()
        );

        let error = get_sample_timestamp(&decoder(true), &frame, time_base)
            .unwrap_err()
            .to_string();
        assert!(error.contains("FFmpeg frame timestamp error"), "{error}");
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

    #[rstest]
    #[case(ffmpeg_next::Error::Other { errno: libc::ENOMEM }, true)]
    #[case(ffmpeg_next::Error::Other { errno: libc::EMFILE }, true)]
    #[case(ffmpeg_next::Error::Other { errno: libc::EIO }, false)]
    #[case(ffmpeg_next::Error::Bug, true)]
    #[case(ffmpeg_next::Error::InvalidData, false)]
    #[case(ffmpeg_next::Error::DecoderNotFound, false)]
    #[case(ffmpeg_next::Error::Other { errno: libc::EINVAL }, false)]
    fn test_ffmpeg_host_fault_classification(
        #[case] error: ffmpeg_next::Error,
        #[case] host_fault: bool,
    ) {
        let classified = ffmpeg_host_fault("decode a frame", &error);
        assert_eq!(classified.is_some(), host_fault, "{error:?}");
        if let Some(classified) = classified {
            let dynamo_error = classified
                .downcast_ref::<DynamoError>()
                .expect("host fault is classified");
            assert_eq!(dynamo_error.error_type(), ErrorType::Internal);
        }
        // The open path keeps its codec hint for media errors.
        let opened = video_open_error(error);
        assert_eq!(
            opened.downcast_ref::<DynamoError>().is_some(),
            host_fault,
            "{opened:#}"
        );
    }
}
