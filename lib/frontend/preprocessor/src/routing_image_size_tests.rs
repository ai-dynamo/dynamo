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
        media::exif_orientation(bytes, ImageFormat::WebP)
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
