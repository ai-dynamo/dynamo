// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The frame facts of a video the frontend does not decode, from its index.
//!
//! A worker that fetches a video URL itself samples frames from what its
//! loader reports: the frame count, the frame rate and the frame size. The
//! router needs the same three facts to lay out the video's tokens.
//! [`VideoHeaderProbe::header`] reads them from the first bytes of the file,
//! without the media data and without decoding.
//!
//! Only MP4 is read. Its `moov` box holds the sample tables, and
//! `dynamo_multimodal::video_decode` reads them from a file that is cut
//! after that box (`Video::open_lenient`). A WebM or Matroska file has no
//! such index: the crate reads every cluster to count the frames, and the
//! rate FFmpeg reports for one (`1e9 / DefaultDuration`, reduced) is not the
//! one the crate reports. Those files get no header.
//!
//! Every answer that is not a header keeps the request on text-prefix
//! routing. A header is only returned for a video whose facts do not depend
//! on which reader reports them: a constant frame rate that the container
//! declares, frames on that rate's grid from time 0, a duration that matches,
//! no rotation, no fragments. [`HeaderUnavailable`] lists the other cases.

use std::ops::Range;
use std::time::Duration;

use anyhow::Result;
use dynamo_multimodal::video::source_frame_indices;
use dynamo_multimodal::video_decode::{Video, VideoDecodeLimits, VideoInfo};

use crate::media::MediaFetchClient;

/// What a worker's video loader reports for a video file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VideoHeader {
    /// Frames in the video track.
    pub frame_count: u64,
    /// Coded frame size, in pixels.
    pub width: u32,
    pub height: u32,
    /// Frames per second, as the container declares it.
    pub source_fps: f64,
}

impl VideoHeader {
    /// The routing identity of the video at `url`: XXH3-64 over a tag, the
    /// URL, these facts and `loader_num_frames`.
    ///
    /// The frontend has no decoded frames to hash, so the URL stands for the
    /// content, as it does for an undecoded image. The facts and the frame
    /// budget are part of the identity because they decide the tokens the
    /// video becomes: a worker that takes this identity as its cache key
    /// must not reuse features that were made from other frames.
    pub(crate) fn identity(&self, url: &str, loader_num_frames: u64) -> u64 {
        let mut hasher = xxhash_rust::xxh3::Xxh3::new();
        hasher.update(b"dynamo:video-url:v1\0");
        hasher.update(&(url.len() as u64).to_le_bytes());
        hasher.update(url.as_bytes());
        hasher.update(&self.frame_count.to_le_bytes());
        hasher.update(&self.width.to_le_bytes());
        hasher.update(&self.height.to_le_bytes());
        hasher.update(&self.source_fps.to_bits().to_le_bytes());
        hasher.update(&loader_num_frames.to_le_bytes());
        hasher.digest()
    }
}

/// Why a video has no [`VideoHeader`]. The reason depends on the file only,
/// so it is cached like a header.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub(crate) enum HeaderUnavailable {
    #[error("not an MP4 file; only an MP4 index is read")]
    NotMp4,
    #[error(
        "the MP4 index (moov) is after the media data, out of reach of a request for the first bytes"
    )]
    IndexAfterMedia,
    #[error("the MP4 index (moov) ends at byte {0}, past the probe limit")]
    IndexTooLarge(u64),
    #[error("the file ends before its MP4 index does")]
    Truncated,
    #[error("a fragmented MP4 keeps its frames outside the index")]
    Fragmented,
    #[error("the video track is rotated or scaled for display")]
    Transformed,
    #[error("the index lists {0} frames, more than the probe reads")]
    TooManyFrames(u64),
    #[error("the index lists frames that are not shown")]
    HiddenFrames,
    #[error("the container declares no constant frame rate")]
    NoConstantRate,
    #[error("the video does not start at time 0")]
    DelayedStart,
    #[error("the frames are not on the grid of the declared frame rate")]
    OffGrid,
    #[error("the duration does not match the frame count and the declared frame rate")]
    DurationMismatch,
    #[error("the container could not be read: {0}")]
    Unreadable(String),
}

/// A header, or the reason the file has none.
pub(crate) type HeaderResult = std::result::Result<VideoHeader, HeaderUnavailable>;

/// How far the duration may be from `frame_count / fps`, in seconds. An MP4
/// edit list gives the duration in movie ticks (1 ms for FFmpeg's muxer,
/// 1/600 s for QuickTime), so an exact comparison would refuse those files.
const DURATION_TOLERANCE_SECS: f64 = 0.002;

/// The most frames a probe reads: 4.8 hours at 30 fps. The crate holds about
/// 70 bytes for each sample while it reads an index, and a small index can
/// declare millions of samples, so the count is checked before the crate
/// sees the file.
const MAX_FRAMES: u64 = 1 << 19;

/// A box of an MP4 file or of another box: its type and where its body is.
struct Mp4Box {
    kind: [u8; 4],
    body: Range<usize>,
    /// The offset after the box, which can be past the bytes at hand.
    end: u64,
}

/// The box that starts at `pos` of `data`, if its header is whole and its
/// size is valid. A size of 0 (to the end of the file) is not accepted: no
/// box that the probe reads uses it.
fn box_at(data: &[u8], pos: usize) -> Option<Mp4Box> {
    let be32 = |at: usize| {
        let bytes = data.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?))
    };
    let (header, size) = match be32(pos)? {
        0 => return None,
        1 => {
            let high = u64::from(be32(pos.checked_add(8)?)?);
            let low = u64::from(be32(pos.checked_add(12)?)?);
            (16, (high << 32) | low)
        }
        size => (8, u64::from(size)),
    };
    if size < header {
        return None;
    }
    let kind = data.get(pos + 4..pos + 8)?.try_into().ok()?;
    let end = (pos as u64).checked_add(size)?;
    let body_end = usize::try_from(end).unwrap_or(usize::MAX).min(data.len());
    Some(Mp4Box {
        kind,
        body: (pos + header as usize).min(body_end)..body_end,
        end,
    })
}

/// The boxes inside `data` that are whole. Iteration stops at the first one
/// that is not; the crate reports what is wrong with it.
fn child_boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        let child = box_at(data, pos)?;
        if child.end > data.len() as u64 {
            return None;
        }
        pos = child.end as usize;
        Some((child.kind, &data[child.body]))
    })
}

/// Where the index of an MP4 is, as far as the first bytes of the file tell.
#[derive(Debug, PartialEq)]
enum Mp4Index {
    /// The `moov` box is whole. The range is its body.
    Here(Range<usize>),
    /// The `moov` box starts in these bytes and ends at this file offset.
    EndsAt(u64),
    /// No `moov` box starts in these bytes. The first box that is not whole
    /// ends at this file offset; the index is not before it.
    After(u64),
}

/// Find the `moov` box among the top-level boxes of `prefix`, the first
/// bytes of an MP4 file.
fn locate_index(prefix: &[u8]) -> Mp4Index {
    let mut pos = 0;
    loop {
        // No header here: the file's next box starts at `pos` or later.
        let Some(top) = box_at(prefix, pos) else {
            return Mp4Index::After(pos as u64);
        };
        let whole = top.end <= prefix.len() as u64;
        match (&top.kind, whole) {
            (b"moov", true) => return Mp4Index::Here(top.body),
            (b"moov", false) => return Mp4Index::EndsAt(top.end),
            (_, true) => pos = top.end as usize,
            (_, false) => return Mp4Index::After(top.end),
        }
    }
}

/// The matrix of a track that is shown as it is stored (ISO/IEC 14496-12,
/// `tkhd`): 16.16 fixed point, and 2.30 in the last column.
const IDENTITY_MATRIX: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

/// The first box of type `kind` inside `data`.
fn child_box<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    child_boxes(data)
        .find(|(found, _)| found == kind)
        .map(|(_, body)| body)
}

/// Check what the crate does not report, before it reads the index, and
/// return the sample count of the first track that is shown.
///
/// Refused: a fragmented file (a prefix holds only some of its frames), a
/// shown track with a display matrix (a worker's loader may rotate the
/// frames, so their size is not the stored one), and a track with more than
/// [`MAX_FRAMES`] samples.
fn check_index(moov: &[u8]) -> std::result::Result<Option<u64>, HeaderUnavailable> {
    let unreadable = |what: &str| HeaderUnavailable::Unreadable(what.to_string());
    let mut first_shown_samples = None;
    for (kind, body) in child_boxes(moov) {
        match &kind {
            // Movie fragments hold the samples; the index holds none.
            b"mvex" => return Err(HeaderUnavailable::Fragmented),
            b"trak" => {
                let tkhd = child_box(body, b"tkhd").ok_or_else(|| unreadable("track header"))?;
                // Version 1 holds three 64-bit fields that are 32-bit in version 0.
                let matrix_at = match tkhd.first() {
                    Some(0) => 40,
                    Some(1) => 52,
                    _ => return Err(unreadable("track header version")),
                };
                // The matrix, then the display width and height.
                let fields: Option<Vec<u32>> = (0..11)
                    .map(|field| {
                        let at = matrix_at + 4 * field;
                        Some(u32::from_be_bytes(tkhd.get(at..at + 4)?.try_into().ok()?))
                    })
                    .collect();
                let fields = fields.ok_or_else(|| unreadable("track header"))?;
                // `stsz`: version and flags, the common sample size, the count.
                let samples = child_box(body, b"mdia")
                    .and_then(|mdia| child_box(mdia, b"minf"))
                    .and_then(|minf| child_box(minf, b"stbl"))
                    .and_then(|stbl| child_box(stbl, b"stsz"))
                    .and_then(|stsz| stsz.get(8..12))
                    .and_then(|count| Some(u64::from(u32::from_be_bytes(count.try_into().ok()?))));
                if let Some(samples) = samples.filter(|&samples| samples > MAX_FRAMES) {
                    return Err(HeaderUnavailable::TooManyFrames(samples));
                }
                // A track with no display size (audio) is not shown.
                if fields[9] == 0 || fields[10] == 0 {
                    continue;
                }
                if fields[..9] != IDENTITY_MATRIX {
                    return Err(HeaderUnavailable::Transformed);
                }
                let samples = samples.ok_or_else(|| unreadable("sample sizes of a shown track"))?;
                first_shown_samples.get_or_insert(samples);
            }
            _ => {}
        }
    }
    Ok(first_shown_samples)
}

/// The header of the MP4 in `bytes`, whose index is at `moov`. `whole` says
/// that `bytes` is the whole file and not its first bytes.
fn read_header(bytes: &[u8], moov: Range<usize>, whole: bool) -> HeaderResult {
    let index_samples = check_index(&bytes[moov])?;
    // Nothing is decoded, so the codec does not matter: H.264 and H.265 are
    // read like VP9. The limits apply to a decode and to Matroska input.
    let limits = VideoDecodeLimits::default();
    let video = if whole {
        Video::open(&bytes, &limits)
    } else {
        // The media data after the index is missing; the index is whole.
        Video::open_lenient(&bytes, &limits)
    }
    .map_err(|error| HeaderUnavailable::Unreadable(error.to_string()))?;
    header_from_facts(&video.info(), &video.frame_times(), index_samples)
}

/// The header of a video with these container facts, if every reader would
/// report the same ones. `frame_times` is the time of each shown frame and
/// `index_samples` the sample count the index gives the video track.
fn header_from_facts(
    info: &VideoInfo,
    frame_times: &[f64],
    index_samples: Option<u64>,
) -> HeaderResult {
    // A rate the container declares is the same number for every reader. One
    // estimated from timestamps is not.
    let source_fps = info
        .declared_fps
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .ok_or(HeaderUnavailable::NoConstantRate)?;
    if info.start_time != 0.0 {
        return Err(HeaderUnavailable::DelayedStart);
    }
    // An edit list can hide frames. The crate does not count them; a loader
    // that reads the sample count does.
    if index_samples != Some(info.frame_count) {
        return Err(HeaderUnavailable::HiddenFrames);
    }
    // Frame `i` is the one a worker gets when it asks for index `i`: the
    // workers' timestamp-to-index rule gives `i` for its time.
    let on_grid = source_frame_indices(frame_times, source_fps)
        .is_ok_and(|indices| indices.iter().copied().eq(0..info.frame_count));
    if !on_grid {
        return Err(HeaderUnavailable::OffGrid);
    }
    let nominal_duration = info.frame_count as f64 / source_fps;
    if (info.duration - nominal_duration).abs() > DURATION_TOLERANCE_SECS {
        return Err(HeaderUnavailable::DurationMismatch);
    }
    if info.width == 0 || info.height == 0 {
        return Err(HeaderUnavailable::Unreadable(
            "frame size of zero".to_string(),
        ));
    }
    Ok(VideoHeader {
        frame_count: info.frame_count,
        width: info.width,
        height: info.height,
        source_fps,
    })
}

/// What the first bytes of a file give.
#[derive(Debug, PartialEq)]
enum Reading {
    Done(HeaderResult),
    /// The header needs the first `usize` bytes of the file.
    NeedPrefix(usize),
}

/// Read the header from `bytes`, the answer to a request for the first
/// `asked` bytes of a file. Fewer bytes than `asked` are the whole file. At
/// most `max_prefix` bytes are ever asked for.
fn read_prefix(bytes: &[u8], asked: usize, max_prefix: usize) -> Reading {
    use HeaderUnavailable::*;

    if bytes.get(4..8) != Some(b"ftyp") {
        return Reading::Done(Err(NotMp4));
    }
    let whole = bytes.len() < asked;
    // Asking again helps only when the file is longer than these bytes and
    // more may be asked for.
    let may_ask = !whole && asked < max_prefix;
    Reading::Done(match locate_index(bytes) {
        Mp4Index::Here(moov) => read_header(bytes, moov, whole),
        Mp4Index::EndsAt(end) if may_ask && end <= max_prefix as u64 => {
            return Reading::NeedPrefix(end as usize);
        }
        Mp4Index::EndsAt(_) if whole => Err(Truncated),
        Mp4Index::EndsAt(end) => Err(IndexTooLarge(end)),
        // The box before the index ends inside the limit, so the whole file
        // may fit in it.
        Mp4Index::After(end) if may_ask && end < max_prefix as u64 => {
            return Reading::NeedPrefix(max_prefix);
        }
        Mp4Index::After(_) if whole => Err(Unreadable("no MP4 index (moov)".to_string())),
        Mp4Index::After(_) => Err(IndexAfterMedia),
    })
}

/// A failed fetch, kept in a form that moka can share among the callers that
/// wait for one probe. A policy refusal must stay one for each of them.
enum FetchFailure {
    Policy(String),
    Other(String),
}

impl FetchFailure {
    fn from_error(error: anyhow::Error) -> Self {
        if crate::media::is_policy_rejection(&error) {
            Self::Policy(error.to_string())
        } else {
            Self::Other(format!("{error:#}"))
        }
    }

    fn to_error(&self) -> anyhow::Error {
        match self {
            Self::Policy(message) => crate::invalid_argument_error(message.clone()),
            Self::Other(message) => anyhow::anyhow!("video header probe failed: {message}"),
        }
    }
}

/// Reads video headers over HTTP, and remembers them.
#[derive(Clone)]
pub(crate) struct VideoHeaderProbe {
    client: MediaFetchClient,
    /// The first request asks for this many bytes.
    first_prefix: usize,
    /// No request asks for more than this many bytes.
    max_prefix: usize,
    /// By the XXH3-64 of the URL: the header, or why the file has none.
    cache: moka::future::Cache<u64, HeaderResult>,
}

impl VideoHeaderProbe {
    /// The index of a minute of 30 fps video with an audio track takes about
    /// 53 KiB (measured on an FFmpeg 6.1 `+faststart` file), so most short
    /// clips need one request.
    const FIRST_PREFIX: usize = 64 * 1024;
    /// About 80 minutes of such a file. Also the largest file that is read
    /// whole when its index is after the media data.
    const MAX_PREFIX: usize = 4 * 1024 * 1024;
    /// One attempt, as for the image size probe: the probe is best effort,
    /// and a slow origin must not hold the request.
    const TIMEOUT: Duration = Duration::from_secs(10);

    /// A probe that fetches with `client`, under its URL policy.
    pub(crate) fn new(client: MediaFetchClient) -> Self {
        Self::with_sizes(client, Self::FIRST_PREFIX, Self::MAX_PREFIX)
    }

    /// [`Self::new`] with other request sizes: `first_prefix` bytes first,
    /// and never more than `max_prefix`.
    pub(crate) fn with_sizes(
        client: MediaFetchClient,
        first_prefix: usize,
        max_prefix: usize,
    ) -> Self {
        Self {
            client,
            first_prefix,
            max_prefix,
            // As the image size cache: bounded, and a day at most, so a URL
            // whose content changes is read again.
            cache: moka::future::Cache::builder()
                .max_capacity(100_000)
                .time_to_live(Duration::from_secs(24 * 60 * 60))
                .build(),
        }
    }

    /// The header of the video at `url`, from at most two ranged requests,
    /// or from the cache.
    ///
    /// `Ok(Err(reason))` means the file has no header this probe accepts.
    /// The reason is cached with the URL, so the file is not fetched again.
    ///
    /// # Errors
    ///
    /// A policy refusal ([`crate::media::is_policy_rejection`]) is terminal
    /// for the request. Every other error is a fetch that failed and may
    /// succeed later: a scheme that is not `http(s)`, a server that does not
    /// answer the range request with 206, a status that is not 2xx, a
    /// timeout. Neither kind is cached.
    pub(crate) async fn header(&self, url: &str) -> Result<HeaderResult> {
        let key = xxhash_rust::xxh3::xxh3_64(url.as_bytes());
        if let Some(cached) = self.cache.get(&key).await {
            return Ok(cached);
        }
        // Concurrent callers for one URL share one probe.
        let probe = self.clone();
        let url = url.to_string();
        self.cache
            .try_get_with(key, async move {
                probe
                    .header_uncached(&url)
                    .await
                    .map_err(FetchFailure::from_error)
            })
            .await
            .map_err(|failure| failure.to_error())
    }

    async fn header_uncached(&self, url: &str) -> Result<HeaderResult> {
        // A `data:` URL, an object-store URL and a file URL are not fetched
        // here. The fetcher would refuse the last two as a policy violation,
        // which is terminal, and they belong to the backend.
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            anyhow::bail!("unsupported url scheme for the video header probe");
        }
        let url = url::Url::parse(url)?;

        let mut asked = self.first_prefix;
        for _ in 0..2 {
            // Each request checks the URL, its DNS answers and every redirect
            // target against the policy, and keeps at most `asked` bytes.
            let prefix = self
                .client
                .fetch_prefix(&url, asked, Some(Self::TIMEOUT))
                .await?;
            // As the image size probe: an origin that ignores the range
            // would send the whole video to every probe.
            anyhow::ensure!(
                prefix.partial,
                "video header probe expected 206 Partial Content, but the server ignored the Range header"
            );
            let max_prefix = self.max_prefix;
            // An index can hold megabytes of sample tables.
            let reading =
                tokio::task::spawn_blocking(move || read_prefix(&prefix.bytes, asked, max_prefix))
                    .await?;
            match reading {
                Reading::Done(header) => return Ok(header),
                Reading::NeedPrefix(len) => asked = len,
            }
        }
        // `read_prefix` asks for more only once.
        Ok(Err(HeaderUnavailable::IndexAfterMedia))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEDIA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../llm/tests/data/media/");

    fn read_media(name: &str) -> Vec<u8> {
        std::fs::read(format!("{MEDIA}{name}")).unwrap_or_else(|_| panic!("fixture {name}"))
    }

    /// `ftyp`, `moov` (bytes 28 to 814), `free`, `mdat`: 8 VP9 frames of
    /// 16x16 at 2 fps.
    const FAST_START: &str = "vp9_gop4_faststart_8.mp4";
    /// `ftyp`, `moov` (bytes 32 to 1306), `free`, `mdat`: 40 H.264 frames of
    /// 64x48 at 10 fps, with B-frames and the edit list that libx264 output
    /// gets. FFmpeg 6.1.1: `ffmpeg -f lavfi -i testsrc2=size=64x48:rate=10
    /// -frames:v 40 -c:v libx264 -pix_fmt yuv420p -movflags +faststart`.
    const H264_FAST_START: &str = "h264_faststart_40.mp4";
    /// `ftyp`, `free`, `mdat`, `moov`: 10 VP9 frames of 320x240 at 10 fps.
    const INDEX_LAST: &str = "triangle_240p_10.mp4";

    fn header(frame_count: u64, width: u32, height: u32, source_fps: f64) -> VideoHeader {
        VideoHeader {
            frame_count,
            width,
            height,
            source_fps,
        }
    }

    /// The header from the first `len` bytes of `bytes`, as one request for
    /// `len` bytes of a longer file gives them.
    fn from_prefix(bytes: &[u8], len: usize) -> Reading {
        read_prefix(&bytes[..len], len, usize::MAX)
    }

    /// The whole file, as a request for more bytes than it has gives it.
    fn from_whole(bytes: &[u8]) -> HeaderResult {
        match read_prefix(bytes, bytes.len() + 1, usize::MAX) {
            Reading::Done(header) => header,
            Reading::NeedPrefix(len) => panic!("asked for {len} bytes of a whole file"),
        }
    }

    #[test]
    fn a_fast_start_mp4_needs_the_bytes_up_to_the_end_of_its_index() {
        let cases = [
            (FAST_START, 814, header(8, 16, 16, 2.0)),
            (H264_FAST_START, 1306, header(40, 64, 48, 10.0)),
        ];
        for (name, index_end, expected) in cases {
            let bytes = read_media(name);
            // Every prefix that holds the index gives the header of the file.
            for len in [index_end, index_end + 1, index_end + 40, bytes.len() - 1] {
                assert_eq!(
                    from_prefix(&bytes, len),
                    Reading::Done(Ok(expected)),
                    "{name}: {len} bytes"
                );
            }
            assert_eq!(from_whole(&bytes), Ok(expected), "{name}");
            // A shorter one says how many bytes the index needs, from the
            // first byte of the `moov` header on.
            let index_start = if name == FAST_START { 28 } else { 32 };
            for len in [index_start + 8, index_start + 100, index_end - 1] {
                assert_eq!(
                    from_prefix(&bytes, len),
                    Reading::NeedPrefix(index_end),
                    "{name}: {len} bytes"
                );
            }
        }
    }

    #[test]
    fn an_index_after_the_media_data_needs_the_whole_file() {
        let bytes = read_media(INDEX_LAST);
        let expected = header(10, 320, 240, 10.0);
        assert_eq!(from_whole(&bytes), Ok(expected));

        // The media data box starts at byte 36 and ends at byte 16766, where
        // the index starts. No prefix holds the index.
        for len in [64, 4096, 16766] {
            // The whole file may fit in a larger request, so ask once.
            assert_eq!(
                read_prefix(&bytes[..len], len, 1 << 20),
                Reading::NeedPrefix(1 << 20),
                "{len} bytes"
            );
            // The last request: the index is out of reach.
            assert_eq!(
                read_prefix(&bytes[..len], len, len),
                Reading::Done(Err(HeaderUnavailable::IndexAfterMedia)),
                "{len} bytes"
            );
        }
        // Media data that ends past the limit: the file cannot fit, so the
        // probe does not ask.
        assert_eq!(
            read_prefix(&bytes[..4096], 4096, 16766),
            Reading::Done(Err(HeaderUnavailable::IndexAfterMedia))
        );
        // The second request returned the whole file.
        assert_eq!(
            read_prefix(&bytes, 1 << 20, 1 << 20),
            Reading::Done(Ok(expected))
        );
    }

    #[test]
    fn an_index_past_the_limit_is_not_fetched() {
        let bytes = read_media(FAST_START);
        assert_eq!(
            read_prefix(&bytes[..256], 256, 813),
            Reading::Done(Err(HeaderUnavailable::IndexTooLarge(814)))
        );
        assert_eq!(
            read_prefix(&bytes[..256], 256, 814),
            Reading::NeedPrefix(814)
        );
    }

    #[test]
    fn a_file_that_ends_inside_its_index_has_no_header() {
        let bytes = read_media(FAST_START);
        assert_eq!(from_whole(&bytes[..600]), Err(HeaderUnavailable::Truncated));
        // The second request got fewer bytes than the index needs.
        assert_eq!(
            read_prefix(&bytes[..600], 814, 4096),
            Reading::Done(Err(HeaderUnavailable::Truncated))
        );
        // Cut inside the box before the index.
        assert!(matches!(
            from_whole(&bytes[..20]),
            Err(HeaderUnavailable::Unreadable(_))
        ));
    }

    #[test]
    fn webm_and_other_bytes_have_no_header() {
        for name in [
            "webm_nonzero_start_6.webm",
            "webm_audio_outlasts_video_6.webm",
        ] {
            let bytes = read_media(name);
            assert_eq!(from_whole(&bytes), Err(HeaderUnavailable::NotMp4), "{name}");
            assert_eq!(
                from_prefix(&bytes, 4096),
                Reading::Done(Err(HeaderUnavailable::NotMp4)),
                "{name}"
            );
        }
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x01\0\0\0\x01\x08\x02\0\0\0";
        for bytes in [&png[..], b"not a video", b"", b"\0\0\0\x08ftyp"] {
            let expected = if bytes.ends_with(b"ftyp") {
                // An MP4 signature and nothing else.
                Err(HeaderUnavailable::Unreadable(
                    "no MP4 index (moov)".to_string(),
                ))
            } else {
                Err(HeaderUnavailable::NotMp4)
            };
            assert_eq!(from_whole(bytes), expected, "{bytes:?}");
        }
    }

    /// The frontend's decoder refuses H.264 and H.265. The probe decodes
    /// nothing, so it reads them: they are what workers decode most.
    #[test]
    fn h264_and_h265_are_read_and_an_unknown_codec_is_not() {
        for (name, expected) in [
            ("triangle_240p_10_h264.mp4", header(10, 320, 240, 10.0)),
            ("triangle_240p_10_h265.mp4", header(10, 320, 240, 10.0)),
        ] {
            assert_eq!(from_whole(&read_media(name)), Ok(expected), "{name}");
        }

        // The sample entry of another codec (MPEG-4 Visual) in place of VP9's.
        let mut bytes = read_media(FAST_START);
        let entry = bytes
            .windows(4)
            .position(|window| window == b"vp09")
            .unwrap();
        bytes[entry..entry + 4].copy_from_slice(b"mp4v");
        let Err(HeaderUnavailable::Unreadable(reason)) = from_prefix(&bytes, 814).into_done()
        else {
            panic!("an unknown codec has no header");
        };
        assert!(reason.contains("mp4v"), "{reason}");
    }

    impl Reading {
        fn into_done(self) -> HeaderResult {
            match self {
                Self::Done(header) => header,
                Self::NeedPrefix(len) => panic!("asked for {len} bytes"),
            }
        }
    }

    /// Replace the 4 bytes at the first `needle` of `bytes`.
    fn patch(bytes: &mut [u8], needle: &[u8], offset: usize, value: [u8; 4]) {
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap();
        bytes[at + offset..at + offset + 4].copy_from_slice(&value);
    }

    #[test]
    fn an_index_that_a_prefix_or_a_loader_reads_differently_has_no_header() {
        let fast_start = read_media(FAST_START);

        // `tkhd` body: version 0, so the matrix is 40 bytes in. Its first
        // two rows as a 90 degree rotation: a = 0, b = 1, c = -1, d = 0.
        let mut rotated = fast_start.clone();
        patch(&mut rotated, b"tkhd", 4 + 40, [0, 0, 0, 0]);
        patch(&mut rotated, b"tkhd", 4 + 44, [0, 1, 0, 0]);
        patch(&mut rotated, b"tkhd", 4 + 52, [0xff, 0xff, 0, 0]);
        patch(&mut rotated, b"tkhd", 4 + 56, [0, 0, 0, 0]);
        assert_eq!(
            from_prefix(&rotated, 814),
            Reading::Done(Err(HeaderUnavailable::Transformed))
        );
        assert_eq!(from_whole(&rotated), Err(HeaderUnavailable::Transformed));

        // A movie-extends box in place of the user-data box of the same size.
        let mut fragmented = fast_start.clone();
        patch(&mut fragmented, b"udta", 0, *b"mvex");
        assert_eq!(
            from_prefix(&fragmented, 814),
            Reading::Done(Err(HeaderUnavailable::Fragmented))
        );

        // `stsz` body: version and flags, the common size, the count.
        let mut huge = fast_start.clone();
        patch(
            &mut huge,
            b"stsz",
            4 + 8,
            (MAX_FRAMES as u32 + 1).to_be_bytes(),
        );
        assert_eq!(
            from_prefix(&huge, 814),
            Reading::Done(Err(HeaderUnavailable::TooManyFrames(MAX_FRAMES + 1)))
        );

        // `elst` body: version and flags, the count, then the first row,
        // which starts with how long it shows the media, in milliseconds.
        // Half of the 4 seconds hides the second half of the frames.
        let mut cut = read_media(H264_FAST_START);
        patch(&mut cut, b"elst", 4 + 8, 2000_u32.to_be_bytes());
        assert_eq!(
            from_prefix(&cut, 1306),
            Reading::Done(Err(HeaderUnavailable::HiddenFrames))
        );
    }

    #[test]
    fn facts_that_readers_report_differently_give_no_header() {
        let bytes = read_media(FAST_START);
        let video = Video::open(&bytes, &VideoDecodeLimits::default()).unwrap();
        let (info, times) = (video.info(), video.frame_times());
        let facts = |change: fn(&mut VideoInfo, &mut Vec<f64>)| {
            let (mut info, mut times) = (info.clone(), times.clone());
            change(&mut info, &mut times);
            header_from_facts(&info, &times, Some(8))
        };

        assert_eq!(facts(|_, _| {}), Ok(header(8, 16, 16, 2.0)));
        // A variable frame rate, or a container that declares none.
        assert_eq!(
            facts(|info, _| info.declared_fps = None),
            Err(HeaderUnavailable::NoConstantRate)
        );
        // An edit list that delays the video.
        assert_eq!(
            facts(|info, _| info.start_time = 1.5),
            Err(HeaderUnavailable::DelayedStart)
        );
        // Frames that the crate does not count as shown.
        assert_eq!(
            facts(|info, times| {
                info.frame_count = 7;
                times.pop();
            }),
            Err(HeaderUnavailable::HiddenFrames)
        );
        // A frame that is missing from the grid: the frames after it are
        // one index off.
        assert_eq!(
            facts(|_, times| times[4..].iter_mut().for_each(|time| *time += 0.5)),
            Err(HeaderUnavailable::OffGrid)
        );
        // A last frame that lasts longer than the others, so readers that
        // divide the frame count by the duration get another rate.
        assert_eq!(
            facts(|info, _| info.duration += 0.5),
            Err(HeaderUnavailable::DurationMismatch)
        );
        // An edit list rounds the duration to a movie tick.
        assert_eq!(
            facts(|info, _| info.duration += 0.001),
            Ok(header(8, 16, 16, 2.0))
        );
    }

    #[test]
    fn the_identity_covers_the_url_the_facts_and_the_frame_budget() {
        let facts = header(8, 16, 16, 2.0);
        let identity = facts.identity("https://example.com/a.mp4", 32);
        assert_eq!(identity, facts.identity("https://example.com/a.mp4", 32));
        // Not the identity of an image at the same URL.
        assert_ne!(
            identity,
            xxhash_rust::xxh3::xxh3_64(b"https://example.com/a.mp4")
        );
        for other in [
            facts.identity("https://example.com/b.mp4", 32),
            facts.identity("https://example.com/a.mp4", 16),
            header(9, 16, 16, 2.0).identity("https://example.com/a.mp4", 32),
            header(8, 32, 16, 2.0).identity("https://example.com/a.mp4", 32),
            header(8, 16, 32, 2.0).identity("https://example.com/a.mp4", 32),
            header(8, 16, 16, 4.0).identity("https://example.com/a.mp4", 32),
        ] {
            assert_ne!(identity, other);
        }
    }

    fn loopback_client() -> MediaFetchClient {
        MediaFetchClient::new(&dynamo_model_card::media_config::MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            ..Default::default()
        })
        .unwrap()
    }

    /// A server that answers `bytes=0-{len-1}` with the first `len` bytes of
    /// `body`, or all of it when it is shorter, exactly `hits` times.
    async fn range_mock(
        server: &mut mockito::ServerGuard,
        path: &str,
        body: &[u8],
        len: usize,
        hits: usize,
    ) -> mockito::Mock {
        let sent = &body[..len.min(body.len())];
        server
            .mock("GET", path)
            .match_header("range", format!("bytes=0-{}", len - 1).as_str())
            .with_status(206)
            .with_header(
                "content-range",
                &format!("bytes 0-{}/{}", sent.len() - 1, body.len()),
            )
            .with_body(sent)
            .expect(hits)
            .create_async()
            .await
    }

    #[tokio::test]
    async fn one_request_reads_an_index_in_the_first_bytes_and_the_answer_is_cached() {
        let bytes = read_media(H264_FAST_START);
        let mut server = mockito::Server::new_async().await;
        let first = range_mock(&mut server, "/video.mp4", &bytes, 2048, 1).await;
        let probe = VideoHeaderProbe::with_sizes(loopback_client(), 2048, 4096);
        let url = format!("{}/video.mp4", server.url());

        for _ in 0..3 {
            assert_eq!(
                probe.header(&url).await.unwrap(),
                Ok(header(40, 64, 48, 10.0))
            );
        }
        first.assert_async().await;
    }

    #[tokio::test]
    async fn a_second_request_asks_for_exactly_the_index() {
        let bytes = read_media(H264_FAST_START);
        let mut server = mockito::Server::new_async().await;
        let first = range_mock(&mut server, "/video.mp4", &bytes, 256, 1).await;
        let second = range_mock(&mut server, "/video.mp4", &bytes, 1306, 1).await;
        let probe = VideoHeaderProbe::with_sizes(loopback_client(), 256, 4096);

        assert_eq!(
            probe
                .header(&format!("{}/video.mp4", server.url()))
                .await
                .unwrap(),
            Ok(header(40, 64, 48, 10.0))
        );
        first.assert_async().await;
        second.assert_async().await;
    }

    #[tokio::test]
    async fn an_index_after_the_media_data_is_read_when_the_whole_file_fits() {
        let bytes = read_media(INDEX_LAST);
        let mut server = mockito::Server::new_async().await;
        // The file has 17557 bytes. Its media data ends at byte 16766.
        let first = range_mock(&mut server, "/fits.mp4", &bytes, 4096, 1).await;
        let whole = range_mock(&mut server, "/fits.mp4", &bytes, 32768, 1).await;
        let fits = VideoHeaderProbe::with_sizes(loopback_client(), 4096, 32768);
        assert_eq!(
            fits.header(&format!("{}/fits.mp4", server.url()))
                .await
                .unwrap(),
            Ok(header(10, 320, 240, 10.0))
        );
        first.assert_async().await;
        whole.assert_async().await;

        // Media data that ends past the limit: one request, then no header,
        // and the reason is cached.
        let only = range_mock(&mut server, "/large.mp4", &bytes, 4096, 1).await;
        let too_small = VideoHeaderProbe::with_sizes(loopback_client(), 4096, 16384);
        let url = format!("{}/large.mp4", server.url());
        for _ in 0..2 {
            assert_eq!(
                too_small.header(&url).await.unwrap(),
                Err(HeaderUnavailable::IndexAfterMedia)
            );
        }
        only.assert_async().await;

        // The media data ends inside the limit and the index does not: two
        // requests, then no header.
        let first = range_mock(&mut server, "/cut.mp4", &bytes, 4096, 1).await;
        let second = range_mock(&mut server, "/cut.mp4", &bytes, 17000, 1).await;
        let cut = VideoHeaderProbe::with_sizes(loopback_client(), 4096, 17000);
        assert_eq!(
            cut.header(&format!("{}/cut.mp4", server.url()))
                .await
                .unwrap(),
            Err(HeaderUnavailable::IndexTooLarge(17557))
        );
        first.assert_async().await;
        second.assert_async().await;
    }

    /// A failed fetch gives no header, is not a policy refusal, and is tried
    /// again: a status that is not 2xx, a server that ignores the range, a
    /// refused connection, and a scheme the probe does not fetch.
    #[tokio::test]
    async fn fetch_failures_are_recoverable_and_not_cached() {
        let bytes = read_media(FAST_START);
        let mut server = mockito::Server::new_async().await;
        let missing = server
            .mock("GET", "/missing.mp4")
            .with_status(404)
            .expect(2)
            .create_async()
            .await;
        let whole = server
            .mock("GET", "/whole.mp4")
            .with_status(200)
            .with_body(&bytes)
            .expect(2)
            .create_async()
            .await;
        let closed_port = {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.local_addr().unwrap().port()
        };
        let probe = VideoHeaderProbe::with_sizes(loopback_client(), 4096, 8192);

        for url in [
            format!("{}/missing.mp4", server.url()),
            format!("{}/whole.mp4", server.url()),
            format!("http://127.0.0.1:{closed_port}/video.mp4"),
            "s3://bucket/video.mp4".to_string(),
            "gs://bucket/video.mp4".to_string(),
            "file:///tmp/video.mp4".to_string(),
            "data:video/mp4;base64,AAAA".to_string(),
        ] {
            for _ in 0..2 {
                let error = probe
                    .header(&url)
                    .await
                    .expect_err("the fetch cannot succeed");
                assert!(
                    !crate::media::is_policy_rejection(&error),
                    "{url} must be a recoverable failure: {error:#}"
                );
            }
        }
        missing.assert_async().await;
        whole.assert_async().await;
    }

    /// A URL, or a redirect target, that the policy refuses fails the
    /// request and is not fetched.
    #[tokio::test]
    async fn policy_refusals_are_terminal() {
        use dynamo_model_card::media_config::MediaFetcher;

        let bytes = read_media(FAST_START);
        let mut server = mockito::Server::new_async().await;
        let video = server
            .mock("GET", "/video.mp4")
            .with_status(206)
            .with_body(&bytes)
            .expect(0)
            .create_async()
            .await;
        let redirect = server
            .mock("GET", "/moved.mp4")
            .with_status(302)
            .with_header("location", "http://localhost:9/video.mp4")
            .expect(1)
            .create_async()
            .await;
        let host = server.url();
        let loopback_only = MediaFetchClient::new(&MediaFetcher {
            allow_direct_ip: true,
            allow_direct_port: true,
            allow_private_ips: true,
            allowed_media_domains: Some(["127.0.0.1".to_string()].into()),
            ..Default::default()
        })
        .unwrap();

        let cases = [
            // The default policy refuses a loopback address.
            (
                MediaFetchClient::new(&MediaFetcher::default()).unwrap(),
                format!("{host}/video.mp4"),
                "Direct IP access is not allowed",
            ),
            (
                loopback_client(),
                format!(
                    "{}/video.mp4",
                    host.replacen("http://", "http://user:secret@", 1)
                ),
                "credentials",
            ),
            (
                loopback_only,
                format!("{host}/moved.mp4"),
                "allowed_media_domains",
            ),
        ];
        for (client, url, reason) in cases {
            let error = VideoHeaderProbe::with_sizes(client, 4096, 8192)
                .header(&url)
                .await
                .expect_err("the policy refuses the URL");
            assert!(
                crate::media::is_policy_rejection(&error),
                "{url}: {error:#}"
            );
            assert!(error.to_string().contains(reason), "{url}: {error:#}");
        }
        video.assert_async().await;
        redirect.assert_async().await;
    }
}
