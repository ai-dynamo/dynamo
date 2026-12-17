// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The size of an image as MM routing reads it from the first bytes of the
//! file, read two ways:
//!
//! - `routed`: the routing path, `OpenAIPreprocessor::dimensions_from_image_bytes`.
//! - `image_crate`: that function as it was while the `image` crate's decoder
//!   read the stored size. It is kept here as the reference.
//!
//! The tests run both over generated files and over prefixes of them, as the
//! ranged fetches of the dimension probe see them (4 KiB, then 64 KiB), under
//! both dimension policies, and compare what the probe does next: use a size,
//! fetch more, or give up.
//!
//! The routing path takes the stored size from `dynamo-multimodal`. For PNG,
//! WebP, BMP, TIFF, ICO, PNM and QOI that is the same `image` crate reader,
//! and the two reads agree on every file here. For JPEG it is libjpeg-turbo
//! and for GIF the first frame, as Pillow reads them. The second half of this
//! file names each kind of JPEG and GIF file with another outcome, next to
//! what Pillow gives for the same file. Pillow is the image loader of the
//! workers that get an image URL.

use std::io::Cursor;

use anyhow::Result;
use image::{ExtendedColorType, ImageEncoder, ImageFormat};

use crate::RoutingImageDimensionPolicy::{self, Encoded, ExifTransposed};
use crate::{OpenAIPreprocessor, media};

/// The bytes that the first and the second ranged fetch ask for.
const SMALL_FETCH: usize = 4 * 1024;
const LARGE_FETCH: usize = 64 * 1024;

/// `(width, height)` of `bytes`, which may be a prefix of the image.
type Read = fn(&[u8], RoutingImageDimensionPolicy, bool) -> Result<(u32, u32)>;

/// The routing path.
fn routed(
    bytes: &[u8],
    policy: RoutingImageDimensionPolicy,
    last_attempt: bool,
) -> Result<(u32, u32)> {
    OpenAIPreprocessor::dimensions_from_image_bytes(bytes, policy, last_attempt)
}

/// The routing path while the `image` crate's decoder read the stored size.
fn image_crate(
    bytes: &[u8],
    policy: RoutingImageDimensionPolicy,
    last_attempt: bool,
) -> Result<(u32, u32)> {
    use image::{ImageDecoder, ImageReader, metadata::Orientation};

    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let format = reader.format();
    let mut decoder = reader.into_decoder()?;
    let (width, height) = decoder.dimensions();
    if policy == Encoded {
        return Ok((width, height));
    }

    let exif = if format == Some(ImageFormat::WebP) {
        crate::exif_routing_parity_tests::webp_orientation(bytes)
    } else {
        decoder.orientation().map_err(Into::into)
    };
    let orientation = match exif {
        Ok(orientation) => orientation,
        Err(_) if last_attempt => Orientation::NoTransforms,
        Err(error) => return Err(error),
    };
    let swaps_axes = matches!(
        orientation,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    );
    Ok(if swaps_axes {
        (height, width)
    } else {
        (width, height)
    })
}

/// What the dimension probe does with the result of one read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// `(width, height)` goes to the token planner.
    Size(u32, u32),
    /// An error before the last attempt: the 64 KiB fetch follows.
    FetchMore,
    /// An error on the last attempt: the image has no routing size, and the
    /// request gets text-prefix routing. The text of the error goes to the
    /// debug log only, so it is not compared.
    NoSize,
}

fn outcome(result: Result<(u32, u32)>, last_attempt: bool) -> Outcome {
    match result {
        Ok((width, height)) => Outcome::Size(width, height),
        Err(_) if !last_attempt => Outcome::FetchMore,
        Err(error) => {
            // The failure class: a skipped image, never a rejected request.
            assert!(!media::is_policy_rejection(&error), "{error:#}");
            Outcome::NoSize
        }
    }
}

/// One read of `bytes` by `read`.
fn probe(
    read: Read,
    bytes: &[u8],
    policy: RoutingImageDimensionPolicy,
    last_attempt: bool,
) -> Outcome {
    outcome(read(bytes, policy, last_attempt), last_attempt)
}

/// An inline `data:` image: one read of the whole payload.
fn inline(read: Read, file: &[u8], policy: RoutingImageDimensionPolicy) -> Outcome {
    probe(read, file, policy, true)
}

/// An image served over HTTP: the number of ranged fetches, and the outcome.
fn fetched(read: Read, file: &[u8], policy: RoutingImageDimensionPolicy) -> (u8, Outcome) {
    let first = &file[..file.len().min(SMALL_FETCH)];
    match probe(read, first, policy, false) {
        Outcome::FetchMore => {
            let second = &file[..file.len().min(LARGE_FETCH)];
            (2, probe(read, second, policy, true))
        }
        done => (1, done),
    }
}

/// The outcome of one read of `bytes`, which is the same for the two readers.
fn same_outcome(
    name: &str,
    bytes: &[u8],
    policy: RoutingImageDimensionPolicy,
    last_attempt: bool,
) -> Outcome {
    let before = probe(image_crate, bytes, policy, last_attempt);
    let now = probe(routed, bytes, policy, last_attempt);
    let len = bytes.len();
    assert_eq!(
        before, now,
        "{name}: {len} bytes, {policy:?}, last_attempt={last_attempt}"
    );
    now
}

// Generated files.

fn noise(len: usize) -> Vec<u8> {
    let mut state = 0x1234_5678u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// Noise of `width` by `height` as the `image` crate's encoder of `format`
/// writes it.
fn encoded(width: u32, height: u32, format: ImageFormat) -> Vec<u8> {
    let pixels = image::RgbImage::from_raw(width, height, noise((width * height * 3) as usize));
    let mut bytes = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(pixels.unwrap())
        .write_to(&mut bytes, format)
        .unwrap();
    bytes.into_inner()
}

/// A little-endian TIFF block of `len` bytes whose one entry is orientation 6.
fn exif(len: usize) -> Vec<u8> {
    let mut block = vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    ];
    block.resize(len, 0);
    block
}

fn jpeg_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut segment = vec![0xFF, marker];
    segment.extend(((payload.len() + 2) as u16).to_be_bytes());
    segment.extend(payload);
    segment
}

/// The offset of the first `marker` of `jpeg`.
fn jpeg_marker(jpeg: &[u8], marker: u8) -> usize {
    jpeg.windows(2)
        .position(|pair| pair == [0xFF, marker])
        .unwrap()
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
    chunk.extend(kind);
    chunk.extend(data);
    chunk.extend(crc.sum().to_be_bytes());
    chunk
}

/// `png` with the checksum of each chunk set right, so that a changed byte
/// reaches the reader of the chunk.
fn png_with_checksums(mut png: Vec<u8>) -> Vec<u8> {
    let mut chunk = 8;
    while let Some(len) = png.get(chunk..chunk + 4) {
        let len = u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize;
        let Some(end) = (chunk + 8)
            .checked_add(len)
            .filter(|end| end + 4 <= png.len())
        else {
            break;
        };
        let mut crc = flate2::Crc::new();
        crc.update(&png[chunk + 4..end]);
        png[end..end + 4].copy_from_slice(&crc.sum().to_be_bytes());
        chunk = end + 4;
    }
    png
}

struct File {
    name: String,
    bytes: Vec<u8>,
    /// `(width, height)` as stored, and after the EXIF orientation.
    stored: (u32, u32),
    shown: (u32, u32),
}

fn file(name: impl Into<String>, bytes: Vec<u8>, stored: (u32, u32), turned: bool) -> File {
    let shown = if turned { (stored.1, stored.0) } else { stored };
    File {
        name: name.into(),
        bytes,
        stored,
        shown,
    }
}

/// Files of the formats whose size still comes from the same reader, and
/// JPEG, whose size now comes from libjpeg-turbo: small ones, ones longer
/// than the 64 KiB fetch, and ones whose metadata moves the size past a
/// fetch boundary.
fn files() -> Vec<File> {
    use ImageFormat::{Bmp, Ico, Jpeg, Png, Pnm, Qoi, Tiff, WebP};
    const SMALL: (u32, u32) = (64, 48);
    const LARGE: (u32, u32) = (640, 480);
    let mut files = Vec::new();
    for (name, format) in [
        ("jpeg", Jpeg),
        ("png", Png),
        ("webp", WebP),
        ("bmp", Bmp),
        ("tiff", Tiff),
        ("pnm", Pnm),
        ("qoi", Qoi),
    ] {
        files.push(file(
            format!("{name} 64x48"),
            encoded(SMALL.0, SMALL.1, format),
            SMALL,
            false,
        ));
        let bytes = encoded(LARGE.0, LARGE.1, format);
        assert!(bytes.len() > LARGE_FETCH, "{name}");
        files.push(file(format!("{name} 640x480"), bytes, LARGE, false));
    }
    files.push(file("ico 64x48", encoded(64, 48, Ico), SMALL, false));

    // An EXIF block of 8 KiB puts the JPEG size after the 4 KiB fetch; one of
    // 60 KiB puts it near the end of the 64 KiB fetch. WebP has its size
    // before the block, which follows the pixels of a small image.
    const TINY: (u32, u32) = (16, 8);
    let large = noise((LARGE.0 * LARGE.1 * 3) as usize);
    let tiny = noise((TINY.0 * TINY.1 * 3) as usize);
    for kib in [8, 60] {
        let mut jpeg = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100);
        encoder.set_exif_metadata(exif(kib * 1024)).unwrap();
        encoder
            .encode(&large, LARGE.0, LARGE.1, ExtendedColorType::Rgb8)
            .unwrap();
        files.push(file(format!("jpeg with {kib} KiB EXIF"), jpeg, LARGE, true));

        let mut webp = Vec::new();
        let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut webp);
        encoder.set_exif_metadata(exif(kib * 1024)).unwrap();
        encoder
            .write_image(&tiny, TINY.0, TINY.1, ExtendedColorType::Rgb8)
            .unwrap();
        files.push(file(format!("webp with {kib} KiB EXIF"), webp, TINY, true));
    }
    // A JPEG segment between the frame header and the scan: the size is
    // stored before the header is complete.
    let jpeg = encoded(SMALL.0, SMALL.1, Jpeg);
    let frame_end = jpeg_marker(&jpeg, 0xC0) + 19;
    let late_scan = [
        &jpeg[..frame_end],
        &jpeg_segment(0xE5, &[0; 0x2000]),
        &jpeg[frame_end..],
    ]
    .concat();
    files.push(file("jpeg with a late scan", late_scan, SMALL, false));
    // PNG chunks before the pixels: an eXIf chunk, and text of 8 KiB and of
    // 100 KiB, which no fetch reaches the end of.
    let png = encoded(SMALL.0, SMALL.1, Png);
    let png_with = |chunk: Vec<u8>| [&png[..33], &chunk, &png[33..]].concat();
    files.push(file(
        "png with eXIf",
        png_with(png_chunk(b"eXIf", &exif(26))),
        SMALL,
        true,
    ));
    for kib in [8, 100] {
        let mut text = b"Comment\0".to_vec();
        text.resize(kib * 1024, b'x');
        files.push(file(
            format!("png with {kib} KiB text"),
            png_with(png_chunk(b"tEXt", &text)),
            SMALL,
            false,
        ));
    }
    files
}

/// Prefix lengths of `bytes`: each of the first 1200, steps through the
/// first 72 KiB and wider steps after it, each length of the step in which
/// the size appears, the lengths next to each fetch size, and the whole file.
fn prefix_lengths(bytes: &[u8]) -> Vec<usize> {
    const STEP: usize = 251;
    let len = bytes.len();
    let mut lengths: Vec<usize> = (0..=len.min(1200)).collect();
    lengths.extend((1200..len.min(72 * 1024)).step_by(STEP));
    lengths.extend((72 * 1024..len).step_by(16381));
    let has_size = |&length: &usize| routed(&bytes[..length], Encoded, true).is_ok();
    if let Some(first) = lengths.iter().copied().find(|length| has_size(length)) {
        lengths.extend(first.saturating_sub(STEP)..first);
    }
    for at in [SMALL_FETCH, LARGE_FETCH, len] {
        lengths.extend(at.saturating_sub(2)..=at + 2);
    }
    lengths.retain(|&length| length <= len);
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// Complete files, inline and over HTTP: the two reads give the size of the
/// file, stored or shown, with the same number of fetches.
#[test]
fn complete_files_give_the_same_size() {
    for File {
        name,
        bytes,
        stored,
        shown,
    } in &files()
    {
        for (policy, (width, height)) in [(Encoded, stored), (ExifTransposed, shown)] {
            assert_eq!(
                same_outcome(name, bytes, policy, true),
                Outcome::Size(*width, *height),
                "{name}, {policy:?}"
            );
            assert_eq!(
                fetched(image_crate, bytes, policy),
                fetched(routed, bytes, policy),
                "{name}, {policy:?}"
            );
            assert_eq!(
                inline(routed, bytes, policy),
                Outcome::Size(*width, *height)
            );
        }
    }
}

/// Prefixes of the files: the same size, the same refetch, or no size on
/// either side.
#[test]
fn prefixes_give_the_same_outcome() {
    for File { name, bytes, .. } in &files() {
        for len in prefix_lengths(bytes) {
            for policy in [Encoded, ExifTransposed] {
                for last_attempt in [false, true] {
                    same_outcome(name, &bytes[..len], policy, last_attempt);
                }
            }
        }
    }
}

/// What the ranged fetches end with, for the files where the fetch size
/// matters. Two fetches: the first 4 KiB were not enough.
#[test]
fn the_fetches_end_the_same_way() {
    let files = files();
    let stored = |file: &File| Outcome::Size(file.stored.0, file.stored.1);
    let shown = |file: &File| Outcome::Size(file.shown.0, file.shown.1);
    type Expect = fn(&File) -> Outcome;
    let none: Expect = |_| Outcome::NoSize;
    let cases: [(&str, RoutingImageDimensionPolicy, u8, Expect); 12] = [
        ("jpeg 640x480", Encoded, 1, stored),
        // The JPEG size needs the header up to the scan.
        ("jpeg with 8 KiB EXIF", Encoded, 2, stored),
        ("jpeg with 60 KiB EXIF", ExifTransposed, 2, shown),
        ("jpeg with a late scan", Encoded, 2, stored),
        // The PNG size needs every chunk up to the pixel data.
        ("png with 8 KiB text", Encoded, 2, stored),
        ("png with 100 KiB text", Encoded, 2, none),
        // The WebP size is before the EXIF block. The orientation is not.
        ("webp with 8 KiB EXIF", Encoded, 1, stored),
        ("webp with 8 KiB EXIF", ExifTransposed, 2, shown),
        ("webp with 60 KiB EXIF", ExifTransposed, 2, shown),
        // The `image` crate's encoder writes the TIFF directory after the pixels.
        ("tiff 64x48", Encoded, 2, stored),
        ("tiff 640x480", Encoded, 2, none),
        ("bmp 640x480", ExifTransposed, 1, stored),
    ];
    for (name, policy, fetches, expect) in cases {
        let file = files.iter().find(|file| file.name == name).expect(name);
        for read in [image_crate as Read, routed] {
            assert_eq!(
                fetched(read, &file.bytes, policy),
                (fetches, expect(file)),
                "{name}, {policy:?}"
            );
        }
    }
}

/// The values that a byte of a seed file takes.
fn some_values(byte: u8) -> Vec<u8> {
    vec![0x00, 0xFF, byte ^ 0x01, byte ^ 0x80, byte.wrapping_add(1)]
}

fn all_values(_: u8) -> Vec<u8> {
    (0..=255).collect()
}

/// Sets each byte of the header of each seed file to each of `values`, and
/// compares the two reads. The seeds are of the formats whose size the
/// `image` crate's reader still reads inside `dynamo-multimodal`. Returns the
/// number of changed files.
fn changed_bytes(values: fn(u8) -> Vec<u8>) -> usize {
    use ImageFormat::{Bmp, Ico, Png, Pnm, Qoi, Tiff, WebP};
    let png = [
        &encoded(16, 8, Png)[..33],
        &png_chunk(b"eXIf", &exif(26)),
        &encoded(16, 8, Png)[33..],
    ]
    .concat();
    let mut webp_exif = Vec::new();
    let mut encoder = image::codecs::webp::WebPEncoder::new_lossless(&mut webp_exif);
    encoder.set_exif_metadata(exif(26)).unwrap();
    encoder
        .write_image(&noise(16 * 8 * 3), 16, 8, ExtendedColorType::Rgb8)
        .unwrap();
    // (name, file, header bytes to change, set the PNG checksums right)
    let seeds: [(&str, Vec<u8>, usize, bool); 8] = [
        ("png", png, 33 + 12 + 26, true),
        ("webp", encoded(16, 8, WebP), 64, false),
        ("webp with EXIF", webp_exif, usize::MAX, false),
        ("bmp", encoded(16, 8, Bmp), 64, false),
        ("tiff", encoded(16, 8, Tiff), usize::MAX, false),
        ("ico", encoded(16, 8, Ico), 96, false),
        ("pnm", encoded(16, 8, Pnm), 32, false),
        ("qoi", encoded(16, 8, Qoi), 32, false),
    ];
    let mut changed = 0;
    for (name, seed, header, checksums) in seeds {
        assert_eq!(
            inline(routed, &seed, Encoded),
            Outcome::Size(16, 8),
            "{name}"
        );
        for position in 0..seed.len().min(header) {
            for value in values(seed[position]) {
                if value == seed[position] {
                    continue;
                }
                let mut bytes = seed.clone();
                bytes[position] = value;
                if checksums {
                    bytes = png_with_checksums(bytes);
                }
                let name = format!("{name}: byte {position} set to {value:#04x}");
                for policy in [Encoded, ExifTransposed] {
                    for last_attempt in [false, true] {
                        same_outcome(&name, &bytes, policy, last_attempt);
                    }
                }
                changed += 1;
            }
        }
    }
    changed
}

/// Headers with one byte changed give the same outcome.
#[test]
fn changed_header_bytes_give_the_same_outcome() {
    assert!(changed_bytes(some_values) > 4000);
}

/// The same with every value of every byte.
#[test]
#[ignore = "takes about a minute"]
fn every_changed_header_byte_gives_the_same_outcome() {
    println!("{} changed files", changed_bytes(all_values));
}

// JPEG and GIF: the files with another outcome than before.
//
// "Pillow" below is Pillow 12.3.0 on libjpeg-turbo 3.1.4.1: the size is
// `Image.open(file).size`, and a file loads when `load()` decodes its pixels.

/// A file of `lib/frontend/llm/tests/data/media`, which holds its bytes as base64.
macro_rules! media_fixture {
    ($name:literal) => {{
        use base64::Engine as _;
        const B64: &str = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../llm/tests/data/media/",
            $name
        ));
        base64::engine::general_purpose::STANDARD
            .decode(B64.trim())
            .unwrap()
    }};
}

fn size((width, height): (u32, u32)) -> Outcome {
    Outcome::Size(width, height)
}

/// `bytes` with `patch` written at `at`.
fn patched(bytes: &[u8], at: usize, patch: &[u8]) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    bytes[at..at + patch.len()].copy_from_slice(patch);
    bytes
}

/// An 8x6 GIF of four colors: the screen descriptor, a global color table, a
/// graphic control extension and one frame that covers the screen.
const GIF: [u8; 59] = [
    71, 73, 70, 56, 57, 97, 8, 0, 6, 0, 145, 0, 0, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 0,
    33, 249, 4, 8, 0, 0, 0, 0, 44, 0, 0, 0, 0, 8, 0, 6, 0, 0, 2, 12, 84, 48, 134, 168, 25, 221,
    216, 113, 112, 74, 89, 0, 0, 59,
];
/// Offsets in `GIF`: the width and height of the screen, the flags of the
/// screen, the first block after the color table, the image descriptor (its
/// separator, then left, top, width, height and flags) and the LZW code size.
const GIF_SCREEN: usize = 6;
const GIF_FLAGS: usize = 10;
const GIF_BLOCKS: usize = 25;
const GIF_FRAME: usize = 33;
const GIF_CODE_SIZE: usize = 43;

/// `GIF` with a comment extension of `len` bytes before its first frame.
fn gif_with_comment(len: usize) -> Vec<u8> {
    let mut gif = GIF[..GIF_BLOCKS].to_vec();
    gif.extend([0x21, 0xFE]);
    for block in vec![b'c'; len].chunks(255) {
        gif.push(block.len() as u8);
        gif.extend(block);
    }
    gif.push(0);
    gif.extend(&GIF[GIF_BLOCKS..]);
    gif
}

/// GIF: the size is the canvas that Pillow opens, which is the logical
/// screen, widened to hold the first frame. The `image` crate gave the
/// screen. Pillow opens each file at the size that routing gives now.
#[test]
fn a_gif_has_the_size_of_its_first_frame_canvas() {
    let frame = GIF_FRAME;
    // (file, the size before, the size now)
    type Case = (&'static str, Vec<u8>, (u32, u32), (u32, u32));
    let cases: [Case; 6] = [
        ("the file as it is", GIF.to_vec(), (8, 6), (8, 6)),
        (
            "a screen of 0x0",
            patched(&GIF, GIF_SCREEN, &[0, 0, 0, 0]),
            (0, 0),
            (8, 6),
        ),
        (
            "a screen of 4x3",
            patched(&GIF, GIF_SCREEN, &[4, 0, 3, 0]),
            (4, 3),
            (8, 6),
        ),
        (
            "a screen of 20x10",
            patched(&GIF, GIF_SCREEN, &[20, 0, 10, 0]),
            (20, 10),
            (20, 10),
        ),
        (
            "a frame at 3,2",
            patched(&GIF, frame + 1, &[3, 0, 2, 0]),
            (8, 6),
            (11, 8),
        ),
        (
            "a frame of 4x3",
            patched(&GIF, frame + 5, &[4, 0, 3, 0]),
            (8, 6),
            (8, 6),
        ),
    ];
    for (name, bytes, before, now) in cases {
        for policy in [Encoded, ExifTransposed] {
            assert_eq!(inline(image_crate, &bytes, policy), size(before), "{name}");
            assert_eq!(inline(routed, &bytes, policy), size(now), "{name}");
            assert_eq!(fetched(routed, &bytes, policy), (1, size(now)), "{name}");
        }
    }
}

/// GIF: a file whose first frame the GIF decoder does not read has no size.
/// The `image` crate gave the screen, 8x6.
#[test]
fn a_gif_without_a_readable_first_frame_has_no_size() {
    let frame = GIF_FRAME;
    let no_color_table = [
        &GIF[..GIF_FLAGS],
        &[0],
        &GIF[GIF_FLAGS + 1..13],
        &GIF[GIF_BLOCKS..],
    ]
    .concat();
    let cases: [(&str, Vec<u8>); 7] = [
        // Pillow opens these at 8x6 and loads them. It skips a byte that
        // starts no block.
        ("no color table", no_color_table),
        (
            "a byte that starts no block",
            patched(&GIF, GIF_BLOCKS, &[0]),
        ),
        (
            "a color table that the screen does not declare",
            patched(&GIF, GIF_FLAGS, &[0]),
        ),
        // Pillow opens these at 8x6 and does not load them.
        ("a frame of 0x0", patched(&GIF, frame + 5, &[0, 0, 0, 0])),
        ("a frame 0 wide", patched(&GIF, frame + 5, &[0, 0])),
        ("a frame 0 high", patched(&GIF, frame + 7, &[0, 0])),
        (
            "an LZW code size of 12",
            patched(&GIF, GIF_CODE_SIZE, &[12]),
        ),
    ];
    for (name, bytes) in cases {
        for policy in [Encoded, ExifTransposed] {
            assert_eq!(inline(image_crate, &bytes, policy), size((8, 6)), "{name}");
            assert_eq!(inline(routed, &bytes, policy), Outcome::NoSize, "{name}");
            assert_eq!(
                fetched(routed, &bytes, policy),
                (2, Outcome::NoSize),
                "{name}"
            );
        }
    }
}

/// GIF: the size needs the image descriptor of the first frame and its local
/// color table, up to 778 bytes past the point where the `image` crate had
/// the screen. A fetch that ends in between costs one more fetch at 4 KiB
/// and the size at 64 KiB. Pillow opens both files at 8x6 and loads them.
#[test]
fn a_gif_frame_at_a_fetch_boundary_costs_a_fetch_or_the_size() {
    // The first prefix length with a size: two bytes into the descriptor
    // before; the descriptor, the code size and the first block length now.
    let first = |read: Read, gif: &[u8]| {
        (0..=gif.len()).find(|&len| read(&gif[..len], Encoded, false).is_ok())
    };
    assert_eq!(first(image_crate, &GIF), Some(GIF_FRAME + 2));
    assert_eq!(first(routed, &GIF), Some(GIF_FRAME + 12));

    // The descriptor starts 6 bytes before the end of each fetch.
    let (small, large) = (gif_with_comment(4038), gif_with_comment(65238));
    let descriptor = |gif: &[u8]| gif.len() - (GIF.len() - GIF_FRAME);
    assert_eq!(descriptor(&small), SMALL_FETCH - 6);
    assert_eq!(descriptor(&large), LARGE_FETCH - 6);
    for policy in [Encoded, ExifTransposed] {
        assert_eq!(fetched(image_crate, &small, policy), (1, size((8, 6))));
        assert_eq!(fetched(routed, &small, policy), (2, size((8, 6))));
        assert_eq!(fetched(image_crate, &large, policy), (2, size((8, 6))));
        assert_eq!(fetched(routed, &large, policy), (2, Outcome::NoSize));
        assert_eq!(inline(routed, &large, policy), size((8, 6)));
    }
}

/// JPEG: libjpeg-turbo reads frame headers that the `image` crate's decoder
/// refuses, so these files had no size. The first four are the output of
/// libjpeg-turbo's `cjpeg` (3.1.0) for one 16x8 image: `-arithmetic`,
/// `-arithmetic -progressive`, `-lossless 1` and `-sample 3x1`. Pillow opens
/// them at 16x8 and loads them, and the file with a DNL segment too. The
/// last file is `cjpeg -precision 12`: Pillow refuses to open it.
#[test]
fn a_jpeg_kind_that_only_libjpeg_turbo_reads_has_a_size() {
    let jpeg = encoded(16, 8, ImageFormat::Jpeg);
    let with_dnl = [&jpeg[..2], &jpeg_segment(0xDC, &[0, 8]), &jpeg[2..]].concat();
    let cases: [(&str, Vec<u8>); 6] = [
        (
            "arithmetic coding",
            media_fixture!("arithmetic_16x8.jpg.b64"),
        ),
        (
            "progressive arithmetic coding",
            media_fixture!("arithmetic_progressive_16x8.jpg.b64"),
        ),
        ("lossless", media_fixture!("lossless_16x8.jpg.b64")),
        ("3x1 sampling", media_fixture!("sampling_3x1_16x8.jpg.b64")),
        ("a DNL segment", with_dnl),
        ("12-bit samples", media_fixture!("twelve_bit_16x8.jpg.b64")),
    ];
    for (name, bytes) in cases {
        assert_eq!(
            fetched(image_crate, &bytes, Encoded),
            (2, Outcome::NoSize),
            "{name}"
        );
        assert_eq!(
            fetched(routed, &bytes, Encoded),
            (1, size((16, 8))),
            "{name}"
        );
        assert_eq!(inline(routed, &bytes, Encoded), size((16, 8)), "{name}");
        // The EXIF orientation needed the `image` crate's decoder too.
        assert_eq!(
            fetched(image_crate, &bytes, ExifTransposed),
            (2, Outcome::NoSize),
            "{name}"
        );
        assert_eq!(
            fetched(routed, &bytes, ExifTransposed),
            (1, size((16, 8))),
            "{name}"
        );
    }
}

/// JPEG: a header that libjpeg-turbo refuses or warns about has no size,
/// where the `image` crate's decoder read one. Pillow opens each file at the
/// size that the `image` crate gave.
#[test]
fn a_jpeg_header_that_libjpeg_turbo_does_not_take_has_no_size() {
    let jpeg = encoded(16, 8, ImageFormat::Jpeg);
    let cmyk = media_fixture!("cmyk_2x2.jpg.b64");
    let (tables, frame) = (jpeg_marker(&jpeg, 0xC4), jpeg_marker(&jpeg, 0xC0));
    // The JFIF version is at byte 11, and the Adobe transform code at byte 17.
    assert_eq!(
        (&jpeg[6..11], &cmyk[6..11]),
        (&b"JFIF\0"[..], &b"Adobe"[..])
    );
    let cases: [(&str, Vec<u8>, (u32, u32)); 4] = [
        // Pillow loads these three.
        (
            "bytes before a marker that belong to no segment",
            [&jpeg[..tables], &[0, 0x11, 0x22], &jpeg[tables..]].concat(),
            (16, 8),
        ),
        ("a JFIF version of 2", patched(&jpeg, 11, &[2]), (16, 8)),
        (
            "an Adobe transform code of 1 in a file of four components",
            patched(&cmyk, 17, &[1]),
            (2, 2),
        ),
        // libjpeg-turbo decodes up to 65500 pixels a side. Pillow opens this
        // file and does not load it.
        (
            "a height of 65535",
            patched(&jpeg, frame + 5, &[0xFF, 0xFF]),
            (16, 65535),
        ),
    ];
    for (name, bytes, before) in cases {
        for policy in [Encoded, ExifTransposed] {
            assert_eq!(inline(image_crate, &bytes, policy), size(before), "{name}");
            assert_eq!(inline(routed, &bytes, policy), Outcome::NoSize, "{name}");
            assert_eq!(
                fetched(routed, &bytes, policy),
                (2, Outcome::NoSize),
                "{name}"
            );
        }
    }
}

/// How the two reads differ over the changed files of one seed.
#[derive(Debug, Default, PartialEq, Eq)]
struct Differences {
    /// No size before, a size now.
    gained: usize,
    /// A size before, no size now.
    lost: usize,
    /// A size before, a size that is not smaller on either side now.
    widened: usize,
}

/// The end of the scan header of `jpeg`: the header that libjpeg-turbo reads.
fn jpeg_header_len(jpeg: &[u8]) -> usize {
    let mut at = 2;
    loop {
        let len = usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        let marker = jpeg[at + 1];
        at += 2 + len;
        if marker == 0xDA {
            return at;
        }
    }
}

/// Sets each byte of the header of each JPEG and GIF seed to each of
/// `values`, and compares the two reads of the changed file. A difference is
/// one of the three kinds of `Differences`:
///
/// - JPEG gains a size where only libjpeg-turbo reads the header, and loses
///   it where libjpeg-turbo refuses the header or warns. The two never read
///   two sizes.
/// - GIF loses the size where the first frame cannot be read, and the canvas
///   is never smaller than the screen. It never gains a size.
fn changed_jpeg_and_gif_bytes(values: fn(u8) -> Vec<u8>) -> Vec<(&'static str, Differences)> {
    let jpeg = encoded(16, 8, ImageFormat::Jpeg);
    let progressive = media_fixture!("progressive_16x12.jpg.b64");
    let cmyk = media_fixture!("cmyk_2x2.jpg.b64");
    let (jpeg_header, progressive_header, cmyk_header) = (
        jpeg_header_len(&jpeg),
        jpeg_header_len(&progressive),
        jpeg_header_len(&cmyk),
    );
    // (name, file, header bytes to change, a GIF)
    let seeds: [(&str, Vec<u8>, usize, bool); 5] = [
        ("jpeg", jpeg, jpeg_header, false),
        ("jpeg, progressive", progressive, progressive_header, false),
        ("jpeg, four components", cmyk, cmyk_header, false),
        ("gif", GIF.to_vec(), usize::MAX, true),
        (
            "gif, local color table",
            encoded(8, 6, ImageFormat::Gif),
            usize::MAX,
            true,
        ),
    ];
    let mut differences = Vec::new();
    for (name, seed, header, gif) in seeds {
        let mut count = Differences::default();
        for position in 0..seed.len().min(header) {
            for value in values(seed[position]) {
                if value == seed[position] {
                    continue;
                }
                let bytes = patched(&seed, position, &[value]);
                let name = format!("{name}: byte {position} set to {value:#04x}");
                for policy in [Encoded, ExifTransposed] {
                    let before = inline(image_crate, &bytes, policy);
                    let now = inline(routed, &bytes, policy);
                    // The first of the two fetches ends as the whole file does.
                    for (read, whole) in [(image_crate as Read, before), (routed as Read, now)] {
                        let first = probe(read, &bytes, policy, false);
                        let expected = match whole {
                            Outcome::NoSize => Outcome::FetchMore,
                            size => size,
                        };
                        assert_eq!(first, expected, "{name}, {policy:?}");
                    }
                    match (before, now) {
                        (before, now) if before == now => {}
                        (Outcome::NoSize, Outcome::Size(..)) => {
                            assert!(!gif, "{name}, {policy:?}");
                            count.gained += 1;
                        }
                        (Outcome::Size(..), Outcome::NoSize) => count.lost += 1,
                        (Outcome::Size(w0, h0), Outcome::Size(w1, h1)) => {
                            assert!(gif && w1 >= w0 && h1 >= h0, "{name}, {policy:?}");
                            count.widened += 1;
                        }
                        _ => panic!("{name}, {policy:?}: {before:?} and {now:?}"),
                    }
                }
            }
        }
        differences.push((name, count));
    }
    differences
}

/// The values of `some_values`, and for a JPEG frame header an
/// arithmetic-coded frame and a precision of 12 bits.
fn some_jpeg_and_gif_values(byte: u8) -> Vec<u8> {
    let mut values = some_values(byte);
    values.extend([0xC9, 12]);
    values
}

/// JPEG and GIF headers with one byte changed differ in the named ways only.
#[test]
fn changed_jpeg_and_gif_header_bytes_differ_in_the_named_ways() {
    for (name, count) in changed_jpeg_and_gif_bytes(some_jpeg_and_gif_values) {
        let gif = name.starts_with("gif");
        assert_eq!(count.gained > 0, !gif, "{name}: {count:?}");
        assert!(count.lost > 0, "{name}: {count:?}");
        assert_eq!(count.widened > 0, gif, "{name}: {count:?}");
    }
}

/// The same with every value of every byte: about 370,000 files.
#[test]
#[ignore = "takes about a minute"]
fn every_changed_jpeg_and_gif_header_byte_differs_in_the_named_ways() {
    for (name, count) in changed_jpeg_and_gif_bytes(all_values) {
        println!("{name}: {count:?}");
    }
}
